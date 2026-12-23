"""Connect one real NeuroVFM feature pair through an engineering-updated compressor to Qwen.

No generation, scoring, training, or clinical claim is made here.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path('/data/workspace/zhujunmiao/longitudinal-mri-rsi')
GPU = 'GPU-38254df3-77d1-cc59-a66d-7654ad1ca955'
MODEL = Path('/data/models/Qwen3.5-4B')
FEATURES = ROOT / 'cache/3d_neurovfm_v1/032ae0485ca6aa6becde.npz'
CHECKPOINT = ROOT / 'runs/engineering_real_v1/shared_difference/partial_0001.pt'


def gpu_state(own=False):
    def call(args):
        return subprocess.run(args, capture_output=True, text=True, check=True, timeout=15).stdout.strip()
    uuid, used, free, temp, util = [v.strip() for v in call([
        'nvidia-smi', '-i', '0', '--query-gpu=uuid,memory.used,memory.free,temperature.gpu,utilization.gpu',
        '--format=csv,noheader,nounits']).split(',')]
    pids = [int(p.strip()) for p in call(['nvidia-smi', '-i', '0', '--query-compute-apps=pid',
                                          '--format=csv,noheader,nounits']).splitlines() if p.strip()]
    if uuid != GPU or int(used) >= 16384 or int(free) < 8192 or int(temp) >= 85:
        raise RuntimeError('GPU safety limit exceeded')
    if any(p != os.getpid() for p in pids) or not own and (pids or int(util) or int(free) < 30720):
        raise RuntimeError('GPU 0 not safely available')
    return dict(used=int(used), free=int(free), temp=int(temp))


def main():
    os.umask(0o077)
    os.environ['CUDA_VISIBLE_DEVICES'] = GPU
    os.environ['HF_HUB_OFFLINE'] = '1'
    if Path.cwd().resolve() != ROOT or any(p.resolve() != p for p in (ROOT, FEATURES, CHECKPOINT, MODEL)):
        raise ValueError('Unsafe path')
    if Path('.project-lock').exists() or shutil.disk_usage(ROOT).free < 50_100_000_000:
        raise RuntimeError('Project busy or disk floor')
    lock = ROOT / '.project-lock'
    lock.mkdir()
    try:
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp', prefix='real-decoder-') as work:
            os.environ.update(HF_HOME=work, XDG_CACHE_HOME=work, TMPDIR=work,
                              CUDA_CACHE_PATH=work, TRITON_CACHE_DIR=work,
                              OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
            sys.path.insert(0, str(ROOT / 'stage4_braindiff_v1'))
            import torch
            from transformers import AutoModelForImageTextToText, AutoTokenizer
            from braindiff_rsi.temporal import LongitudinalCompressor
            from braindiff_rsi.projection import EvidencePrefixProjector
            from braindiff_rsi.train import _load_feature_pair

            torch.set_num_threads(2)
            torch.set_num_interop_threads(1)
            initial = gpu_state()
            if torch.cuda.device_count() != 1:
                raise RuntimeError('Device isolation failed')
            torch.cuda.set_per_process_memory_fraction(13 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
            cfg = (MODEL / 'config.json').read_bytes()
            width = json.loads(cfg)['text_config']['hidden_size']
            if width != 2560:
                raise ValueError('Decoder width differs')
            # Read exactly the frozen extracted features, not raw patches or labels.
            x, valid = _load_feature_pair(FEATURES)
            assert x.shape == (2, 2016, 768) and valid.shape == (2, 2016)
            state = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
            if state['mode'] != 'shared_difference' or state['model_kwargs']:
                raise ValueError('Unexpected engineering checkpoint')
            compressor = LongitudinalCompressor(mode=state['mode'], **state['model_kwargs']).eval()
            compressor.load_state_dict(state['model'], strict=True)
            compressor = compressor.cuda()
            torch.manual_seed(17)
            projector = EvidencePrefixProjector(64, width).eval().cuda()
            with torch.inference_mode():
                evidence = compressor(x.unsqueeze(0).cuda(), valid.unsqueeze(0).cuda())
                if evidence.logits.shape != (1, 5) or not torch.isfinite(evidence.logits).all():
                    raise RuntimeError('Invalid compressor output')
                prefix, prefix_mask = projector(evidence.time_embeddings, evidence.valid_bins)
                if prefix.shape != (1, 128, width) or prefix_mask.shape != (1, 128) or not prefix_mask.any():
                    raise RuntimeError('Invalid visual prefix')
                if not torch.isfinite(prefix[prefix_mask.cuda()]).all():
                    raise RuntimeError('Non-finite visual embeddings')
                started = time.monotonic()
                tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
                model = AutoModelForImageTextToText.from_pretrained(
                    MODEL, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
                    device_map={'': 0}, attn_implementation='sdpa').eval().requires_grad_(False)
                gpu_state(own=True)
                ids = tokenizer('Compare the two time points.', return_tensors='pt').input_ids.cuda()
                words = model.get_input_embeddings()(ids)
                sequence = torch.cat([prefix.to(words), words], dim=1)
                mask = torch.cat([prefix_mask.to(torch.long).cuda(), torch.ones_like(ids)], dim=1)
                ready = time.monotonic()
                logits = model(inputs_embeds=sequence, attention_mask=mask, use_cache=False,
                               logits_to_keep=1).logits
                torch.cuda.synchronize()
                after = gpu_state(own=True)
                if logits.shape[:2] != (1, 1) or not torch.isfinite(logits).all():
                    raise RuntimeError('Invalid decoder logits')
                report = dict(kind='real_frozen_neurovfm_to_engineering_compressor_to_random_prefix_projector_qwen_forward_only',
                              trained_for_prediction=False, feature_case='032ae0485ca6aa6becde',
                              feature_source='real T0/T1 atlas MRI encoded by local official weights with pure-PyTorch fallback',
                              neurovfm_feature_width=768, compressor_checkpoint_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
                              compressor_logits_finite=True, valid_spatial_bins=int(evidence.valid_bins.sum()),
                              prefix_shape=list(prefix.shape), decoder_logits_shape=list(logits.shape),
                              model_config_sha256=hashlib.sha256(cfg).hexdigest(), load_s=round(ready-started,3),
                              forward_s=round(time.monotonic()-ready,3),
                              allocated_mib=torch.cuda.max_memory_allocated()//2**20,
                              reserved_mib=torch.cuda.max_memory_reserved()//2**20,
                              device_peak_mib=max(initial['used'],after['used']),
                              device_max_c=max(initial['temp'],after['temp']),
                              gpu=GPU, torch=torch.__version__, transformers=__import__('transformers').__version__,
                              backend='Qwen BF16 SDPA; one forward; no generated answer evaluated')
                with (ROOT / 'state/decoder_real_features_v1.json').open('x') as f:
                    json.dump(report, f, indent=2)
                print(json.dumps(report))
    finally:
        lock.rmdir()


if __name__ == '__main__':
    main()
