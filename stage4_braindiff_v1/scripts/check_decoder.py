"""Offline, single forward wiring check. No NeuroVFM, training, or predictions."""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

from preflight import ROOT, GPU_UUID, command

MODEL = Path('/data/models/Qwen3.5-4B')
SAMPLE = ROOT / 'cache/3d_braindiff_v1/032ae0485ca6aa6becde.npz'
sys.path.insert(0, str(ROOT / 'stage4_braindiff_v1'))


def guard(stats, initial=False):
    query = 'uuid,memory.used,memory.free,temperature.gpu,utilization.gpu'
    uuid, *values = command('nvidia-smi', '-i', '0', '--query-gpu=' + query,
                            '--format=csv,noheader,nounits').split(',')
    used, free, temp, util = map(int, values)
    pids = command('nvidia-smi', '-i', '0', '--query-compute-apps=pid',
                   '--format=csv,noheader,nounits').splitlines()
    if (uuid.strip() != GPU_UUID or used >= 16384 or free < 8192 or temp >= 85
            or any(int(p) != os.getpid() for p in pids)
            or initial and (pids or util or free < 30720)):
        raise RuntimeError('GPU 0 safety check failed')
    stats['max_used_mib'] = max(used, stats.get('max_used_mib', 0))
    stats['max_c'] = max(temp, stats.get('max_c', 0))


def watch(stop, stats):
    while not stop.wait(1):
        try:
            guard(stats)
        except Exception:
            print('GPU guard stopped decoder check', file=sys.stderr, flush=True)
            os._exit(75)


def check(stats):
    import numpy as np
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from braindiff_rsi.temporal import LongitudinalCompressor
    from braindiff_rsi.projection import EvidencePrefixProjector

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Device isolation failed')
    torch.cuda.set_per_process_memory_fraction(13 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(17)
    cfg = (MODEL / 'config.json').read_bytes()
    width = json.loads(cfg)['text_config']['hidden_size']
    meta = json.loads(SAMPLE.with_suffix('.json').read_text())
    if meta['partition'] != 'train' or meta['source_order'] != ['T0', 'T1'] or width != 2560:
        raise ValueError('Unexpected sample or model')
    with np.load(SAMPLE, allow_pickle=False) as pair:
        x = torch.from_numpy(pair['tokens']).float().unsqueeze(0)
        valid = torch.from_numpy(pair['valid']).bool().unsqueeze(0)
    if x.shape != (1, 2, 2016, 1024) or not torch.isfinite(x).all():
        raise ValueError('Invalid raw patches')
    with torch.no_grad():
        # Deliberately exercise only the prefix interface with raw patches.
        out = LongitudinalCompressor(feature_dim=1024, mode='shared_difference')(x, valid)
        prefix, mask = EvidencePrefixProjector(64, width)(out.time_embeddings, out.valid_bins)
        prefix = prefix[:, mask[0]]
        if not 0 < prefix.shape[1] <= 128 or not torch.isfinite(prefix).all():
            raise ValueError('Invalid prefix')
        start = time.monotonic()
        tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
            device_map={'': 0}, attn_implementation='sdpa').eval().requires_grad_(False)
        guard(stats)
        ids = tokenizer('Compare the two time points.', return_tensors='pt').input_ids.cuda()
        words = model.get_input_embeddings()(ids)
        seq = torch.cat([prefix.to(words), words], dim=1)
        torch.cuda.synchronize()
        ready = time.monotonic()
        logits = model(inputs_embeds=seq, attention_mask=torch.ones(seq.shape[:2], device='cuda',
                       dtype=torch.long), use_cache=False, logits_to_keep=1).logits
        torch.cuda.synchronize()
        if logits.shape[:2] != (1, 1) or not torch.isfinite(logits).all():
            raise RuntimeError('Invalid decoder output')
        stats.update(kind='raw_patch_wiring_only', neurovfm=False, trained=False,
                     model_config_sha256=hashlib.sha256(cfg).hexdigest(), prefix=list(prefix.shape),
                     decoder_output=list(logits.shape), load_s=round(ready-start, 3),
                     forward_s=round(time.monotonic()-ready, 3), gpu=GPU_UUID,
                     allocated_mib=torch.cuda.max_memory_allocated() // 2**20,
                     reserved_mib=torch.cuda.max_memory_reserved() // 2**20)
        guard(stats)


def main():
    os.umask(0o077)
    if Path.cwd().resolve() != ROOT or any(p.resolve() != p for p in (ROOT/'state', SAMPLE, ROOT/'tmp')):
        raise ValueError('Unexpected root or symlink')
    if shutil.disk_usage(ROOT).free < 50_500_000_000 or int(command('du','-sb',str(ROOT)).split()[0]) > 7_500_000_000:
        raise RuntimeError('Insufficient disk headroom')
    stats = {}
    guard(stats, initial=True)
    lock = ROOT / '.project-lock'
    lock.mkdir()
    try:
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp', prefix='decoder-') as work:
            os.environ.update(CUDA_VISIBLE_DEVICES=GPU_UUID, HF_HUB_OFFLINE='1', HF_HOME=work,
                              XDG_CACHE_HOME=work, TMPDIR=work, CUDA_CACHE_PATH=work,
                              TRITON_CACHE_DIR=work, TORCHINDUCTOR_CACHE_DIR=work,
                              TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2',
                              OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
            stop = threading.Event()
            thread = threading.Thread(target=watch, args=(stop, stats), daemon=True)
            thread.start()
            try:
                check(stats)
            finally:
                stop.set()
                thread.join()
        with (ROOT/'state/decoder_wiring_v1.json').open('x') as f:
            json.dump(stats, f, indent=2)
        print(json.dumps(stats))
    finally:
        lock.rmdir()


if __name__ == '__main__':
    main()
