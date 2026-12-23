# 实验 1B：Qwen3.5-4B MRI 输入表示

最新结果见 [结果_2026-12-19.md](结果_2026-12-19.md)：2026-12-19 已恢复 CUDA 并完成
四组 smoke、156 个正式请求和配对分析，所有输出为有效 JSON。

2026-12-14 用户追加授权：明确使用 GPU 0，且没有人工审核条件。
本次执行改为 `automatic_unverified` 探索性比较，以自动结构质控替代人工执行门槛；
不再把 10/12 人工可判作为运行前提，不伪造 `visible`、`change_judgeable` 或人工审核记录。
下文的人工审核步骤保留作后续可选的临床验证，不阻塞本轮运行。

共用 GPU 0 时 vLLM 显存比例降至 0.40，本实验进程显存上限 24 GiB，
设备至少预留 8 GiB；物理 UUID 固定。通过进程组识别自己的 GPU worker，
记录已有进程，退出时只清理自己的进程组，并验证原有进程仍在。
各组使用同一推理参数重跑，因此与旧 0.55 结果的直接差值仅作背景参考。

自动模式命令：`bash scripts/run_auto_input_study.sh`。该命令复核文件校验和、
日期顺序、序列来源、坐标、非空图像、图片数量、输入字段及 CPU token 预算，
运行四组 smoke 后再运行 156 个正式请求，最后做配对分析。
报告原文证据只在质控程序读取，不进入推理输入；所有病例均保留。
病灶可见性、变化可判性和局部配准质量仍未独立核实，不能从分数反推这些条件已满足。

GPU 0 的真实 smoke 曾在 CUDA 初始化阶段失败，原始失败记录保留在
`results/qwen35_input_auto_v1_axial8_mosaic_smoke/`。未产生预测，清理已验证。
续跑使用 `qwen35_input_auto_v2_*`，不覆盖原失败记录。每次启动首先调用一个
全新进程执行 `torch.cuda.init()` 并核验 UUID；失败即停止，不反复加载模型。
单独预检命令：`.venv/bin/python -m mri_exp.cli cuda-preflight --gpu 0 --confirm-gpu-use`。

自动质控发现 4 对在高位轴向存在部分空白面板，这些位置和警告逐例保存。
部分空白不会删除病例或暗改抽层位置；整期输入全空、哈希/时间/序列/坐标失败才阻断运行。

研究范围为现有 12 对 development 病例。本轮没有新增 MRI、没有更新模型参数。
旧的 `qwen35_dev_v1`、`qwen35_smoke_v1` 和原始病例清单由 SHA256 清单保护。
新渲染、审核、预算和预测使用独立的文件名。原始影像、报告和渲染图保留在服务器。

## 固定规则与四组输入

两期使用同序列、RAS 坐标、相同物理位置。只在网格不同时重采样。
所有组沿用原来的逐体积正信号 1/99 百分位窗，不引入共同窗宽这一额外变量。
每格 280×280，解剖图最长边 256 px。选层不读取当前报告或病灶标签。

| 组 | variant | 每期内容 | 每次 complete 请求图片数 | 原始图尺寸 |
|---|---|---|---:|---|
| R0 | axial8_mosaic | 原有 8 层轴位拼图 | 2 | 1120×592 |
| R1 | axial16_mosaic | 同范围 16 层轴位拼图 | 2 | 1120×1152 |
| R2 | triplane16_mosaic | 8 轴位、4 冠状位、4 矢状位 | 2 | 1120×1152 |
| R3 | axial8_independent | R0 的同 8 层拆成独立图片 | 16 | 每张 280×280 |

R0 的 24 张图必须与原始基线逐字节一致；R3 与 R0 的每个面板像素一致。
R1 的轴位位置为 `-32,-25,-17,-10,-2,5,13,20,28,35,43,50,58,65,73,80 mm`，
是相同范围的 16 个近似均匀位置，间距为 7–8 mm。
R2 的冠状位 y=`-48,-16,16,48 mm`，矢状位 x=`-48,-16,16,48 mm`。
它们是预先固定的候选规则，不保证覆盖任何特定病灶。

R0/R3 比较图片打包方式；R1/R2 比较相同面板数下的解剖方向。
R0/R1 的视觉预算不同，属于“覆盖密度和成本一起变化”的实用比较，不能宣称独立分离了密度效应。
报告必须列出实际处理后的尺寸、图像 token、总 token、耗时和显存；不把多图当作免费信息。

## 服务器准备

工作目录：`/data/workspace/zhujunmiao/longitudinal-mri-rsi`。

```bash
bash scripts/prepare_input_study.sh
```

该脚本串行运行测试、生成四组渲染及审核页、执行 CPU processor 检查。
CPU 至多两线程，不读取 GPU 参数权重，不安装或修改共享包。
预算检查只读使用 `/data/venvs/vllm/bin/python` 的原版 AutoProcessor，
每张图记录 `image_grid_thw`、缩放尺寸和视觉 token；每例 complete 实际处理后的
token 长度用于验证其他条件的 token 展开计算。它是 CPU 预检，不能替代真实 vLLM smoke。

查看准备状态：

```bash
.venv/bin/python -m mri_exp.cli input-study-status
```

## 人工审核

审核页不显示模型预测，报告参考答案在默认折叠区。先看图，再核对报告证据。
对每种表示的 12 对病例分别核对：

- 时间顺序、同序列、方向；相同 atlas 网格不能替代局部配准审核。
- `coverage`: `visible / not_visible / uncertain`。
- `change_judgeable`: `change_judgeable / not_judgeable / uncertain`。
- 在服务器阅片器中检查原序列可判性，并记录 `full_volume_judgeable`、`registration_quality` 和备注。

服务仅在需要人工查看时临时启动，默认 20 分钟、最长 1 小时：

```bash
.venv/bin/python -m mri_exp.cli serve-review --port 8765 --seconds 1200
```

本机另开 SSH 终端：

```powershell
ssh -N -L 127.0.0.1:8765:127.0.0.1:8765 gpu-server
```

打开 `http://127.0.0.1:8765/`。网页查看会经隧道传输所查看图片，设置 `Cache-Control: no-store`，
不需要把 MRI 文件下载或另存到本机。如果要求任何影像字节都不离开服务器，就只使用服务器已有桌面阅片器。
服务只能 GET 审核页和其 PNG 白名单，不能访问原始 MRI、任意报告、目录列表或修改文件。
不启动公司现有服务，不设置后台自启。

填写服务器上的 `data/private/image_review_template_<variant>.jsonl`，另存为正式审核文件。
每条决定必须保留模板中的 `render_variant` 和 `layout_digest`。

```bash
.venv/bin/python -m mri_exp.cli image-review --variant axial8_mosaic --decisions data/private/image-review-R0.jsonl
```

其余三组同理。没有真实阅片不能把默认的 unknown/空值批量填为 visible。
全量推理要求四组都审核完，且每组至少 10/12 可判。这是本次选型的工作门槛，
不是统计证明或临床标准。不足就报告输入不足，不偷偷剔除病例来提高成绩。

## 推理与断点恢复

空闲必须同时满足：没有计算进程、利用率不超过 5%、至少 30 GiB 可用、主机可用内存至少 32 GB。
GPU 编号及物理 UUID 固定，不自动抢占或切换。当前有其他进程的卡不能使用。

```bash
bash scripts/run_input_study.sh 0
```

这个命令只在 GPU 0 已空闲且获准时运行。先对四种表示分别做 1 例 technical smoke，
检查图片数、T0 报告、输出格式、显存和临时进程组清理，再读取人工审核门槛。
Technical smoke 是输入接口验证，不是病灶可见性或标签质量认证。

主实验：各组 `complete,image_only,time_swap` 共 144 请求；R0 再跑 `no_image` 共 12 请求，
四组共享该文本对照，合计 156（另加 4 次 smoke）。使用自由 JSON、关闭 thinking、贪心解码。
默认 8K 上下文，BF16，单请求；R0–R2 服务图片上限 2，R3 上限 16。
设备显存每秒观测，超过 28 GiB 或观测失败只停止本次启动的进程组。

所有 resume 检查模型、提示、协议、manifest、条件、病例和 GPU UUID；已存在预测不覆盖。
运行脚本在资源或审核不足时退出，不能留在后台等待并抢卡。

## 结果与后续

`compare-inputs` 输出各类支持数、混淆矩阵、JSON 有效率、Macro-F1、balanced accuracy、
配对 bootstrap 差值区间、反向一致性和两个方向同时正确率、资源及错误表。
缺失和无效输出留在分母。审核结果和推理时的文本输入摘要均记录在 run 中。
全稳定预测也会有高反向一致性，必须结合双向正确率解读。

先按审核和资源门槛筛选候选，再看配对 Macro-F1；差值小于 0.10 或差值区间跨 0 时不宣称更优。
12 对且部分标签只有 1 对，bootstrap 仅作探索性描述。不能从两个独立区间重叠与否推出显著性。
最终冻结仍需确认，代码不会自动将开发集最高分变成训练协议。

选定候选后才补 `latest_only`、`wrong_patient` 和坐标平移探针；平移探针需要
`complete + image_only + time_swap` 才能同时比较不含报告的正反方向。
没有选定方案前不提前执行这部分。之后需另取独立病例验证，不在本轮下载。
实验代码所在本机目录没有 Git 仓库，因此本轮以文件和服务器代码备份交付，不自动初始化仓库或提交。
