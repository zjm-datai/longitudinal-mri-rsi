# BrainDiff 源码拆解与单卡改进方案

决策：在 [3D 主线](MODEL_ARCHITECTURE_V3_3D.md) 上，第一处改 **每期独立压缩影像的连接器**。在两期共享的三维网格上，让同一对区域共享压缩权重，同时保留时间顺序。只在该模块能帮助判别方向后，才把它接到 Qwen3.5-4B 并测试自适应出题。这是研究假设与接口设计，尚未运行新模型。

## 1. 对照哪个版本

以 [BrainDiff v3 §3.3–3.6、§5、附录表 5](https://arxiv.org/html/2609.00593v3) 和 [仓库快照 e9f15f1](https://github.com/jhuldr/BrainDiff/tree/e9f15f1051b06f8e739bd81070f91c7213ffe355) 为准。以下行号均指该快照，未执行第三方代码。

| 环节 | 原实现 | 对我们意味着什么 |
|---|---|---|
| 体积到网格 | [transforms.py:18–52](https://github.com/jhuldr/BrainDiff/blob/e9f15f1051b06f8e739bd81070f91c7213ffe355/braindiff/src/braindiff/data/transforms.py#L18-L52) 对 1 mm RAS 模板翻轴、换轴、沿深度每 4 层平均并裁边，得到 D×H×W = 48×224×192，前景 0.5/99.5 百分位缩放。块 4×16×16，按宽度最快展平为 12×14×12 = 2,016 个 1,024 维输入块。 | 每格名义跨度约 16 mm，不等于能辨识 16 mm 以下病灶，也不能断言必然丢失。检查两期仿射、方向、脑区覆盖、裁边及局部偏移；本地 atlas 不满足模板条件时禁止直接套用 reshape。 |
| 视觉编码器 | [encoder.py:21–129](https://github.com/jhuldr/BrainDiff/blob/e9f15f1051b06f8e739bd81070f91c7213ffe355/braindiff/src/braindiff/models/encoder.py#L21-L129) 使用 NeuroVFM ViT-B、三维坐标、打包序列，MRI 归一化常数 0.3141/0.2623。第 9 层残差流和末层均可表示成 `[S,2016,768]`，S 为实际序列体积数。 | 第一轮只用共同 FLAIR，否则共同 T2w。每次前向一个体积，两期复用同一组冻结权重；只缓存一种层输出。不能直接调用通用 AutoModel 传五维体积。 |
| 连接器 | [connector.py:14–45](https://github.com/jhuldr/BrainDiff/blob/e9f15f1051b06f8e739bd81070f91c7213ffe355/braindiff/src/braindiff/models/connector.py#L14-L45)、[braindiff.py:122–155](https://github.com/jhuldr/BrainDiff/blob/e9f15f1051b06f8e739bd81070f91c7213ffe355/braindiff/src/braindiff/models/braindiff.py#L122-L155)：加模态嵌入，各序列独立经 Perceiver 和投影，`2016×768 → 64×768 → 64×5120`。按既往、当前及四种序列组装，缺序列用存在标记跳过。 | 单序列双期实际 128 个视觉向量；四序列齐全最多 512。每期用相同压缩器不保证同编号查询对应同一脑区。改动点在 `encode()` 之后、独立 `connector(f)` 之前，需要先按患者、序列配对，不能假设批内第 i 个体积天然对应。 |
| 第一阶段 1-D | [stage1.py:49–131](https://github.com/jhuldr/BrainDiff/blob/e9f15f1051b06f8e739bd81070f91c7213ffe355/braindiff/src/braindiff/models/stage1.py#L49-L131)、[stage1.yaml](https://github.com/jhuldr/BrainDiff/blob/e9f15f1051b06f8e739bd81070f91c7213ffe355/braindiff/src/braindiff/configs/stage1.yaml)：双期无旧报告的状态文本任务混合单次检查任务，目标文本的 token 交叉熵。冻结视觉 1–9 层，训练 10–12 层及末端归一化、模态嵌入、连接器、解码 LoRA。论文表 5 共 114.94 M；10 轮，按验证集任意变化的似然 AUC 选轮次。 | 我们只有病例级弱标签，无法假定有原论文的框或多标签病理监督。先用小判别头验证视觉表征，不能称作完整复现。 |
| 第二阶段 | [stage2.yaml](https://github.com/jhuldr/BrainDiff/blob/e9f15f1051b06f8e739bd81070f91c7213ffe355/braindiff/src/braindiff/configs/stage2.yaml)、[datasets.py:186–216](https://github.com/jhuldr/BrainDiff/blob/e9f15f1051b06f8e739bd81070f91c7213ffe355/braindiff/src/braindiff/data/datasets.py#L186-L216)、[braindiff.py:152–172](https://github.com/jhuldr/BrainDiff/blob/e9f15f1051b06f8e739bd81070f91c7213ffe355/braindiff/src/braindiff/models/braindiff.py#L152-L172)：冻结整个视觉编码器，继续训练模态嵌入、连接器与 [Qwen3-14B attention LoRA](https://github.com/jhuldr/BrainDiff/blob/e9f15f1051b06f8e739bd81070f91c7213ffe355/braindiff/src/braindiff/models/decoder.py#L13-L46)（q/k/v/o，r=16，α=32），表 5 共 93.68 M。旧报告最多 384 tokens，保留 Impression。状态行与报告同属目标，按有效目标 token 平均 CE，生成后剥离状态行。 | 解码器自己生成状态，推理不提供参考状态。我们的 4B 需重建投影，不能直接加载 5120 维投影或 14B LoRA。保留生成状态行，另看正文是否把方向写反。 |

**标签口径不同。** [prompts.py:9–42](https://github.com/jhuldr/BrainDiff/blob/e9f15f1051b06f8e739bd81070f91c7213ffe355/braindiff/src/braindiff/models/prompts.py#L9-L42) 允许 NEW、WORSENED、IMPROVED、RESOLVED 多状态并存，无变化有专门句式。我们是一个主要病灶的五选一；`stable` 不表示全脑无变化，增大也不等于所有形式的恶化。先限定为目标病灶的变化句，不能直接把我们的 Macro-F1 和原文 Rad-Δ macro-MCC 排名比较。

**旧版反例。** [v2 §5.2、表 7 和附录 S3](https://arxiv.org/html/2609.00593v2) 已尝试 27 邻域对齐与局部残差，报告指标 rg_er 差值 +0.0009，95% CI [−0.0048,+0.0065]。该结果不能推出所有局部比较无效。v2 的反事实损失、旧报告 dropout 和四阶段流程不归到当前 v3 的两阶段默认配置。v3 §5.2 已区分模型似然辨别与生成表述，不能把“先判状态”或发现两者有差距作为我们的创新。

## 2. 唯一优先改动：同一区域，两期共用一组压缩权重

[3A 的 7 个非稳定验证病例只有 2 个双向都答对](EXPERIMENT_3A.md#validation-results)。这提示需要直接测方向，不能据此推断压缩器就是病因。假设：在相同视觉 token 数下，压缩前共同选区会减少把增大说成缩小、把新增说成消失的错误。失败条件见第 4 节。

1. 固定 T0/T1 为时间标记，序列另存。输入 `F[2,2016,768]`，保留坐标映射与有效视野；不把零填充当病灶消失。共同可评区和配准失败比例单列，不用 T1 报告、参考部位、模型答案选区。输出空间格子是粗证据，不是病灶掩膜。
2. 两期共用 `h[t,p]=GELU(Linear(768,64)(F[t,p]))`。按 12×14×12 网格沿三轴分为 4×4×4 个箱，长度分别取 `(3,3,3,3)`、`(3,4,4,3)`、`(3,3,3,3)`。每箱内对共同有效位置计算下式，空箱屏蔽。首版固定 λ=1，不在验证病例上调参。

```text
s[t,p] = Linear(64,1)(h[t,p])                       # 两期共享参数
独立基线 I：w[t] = softmax_in_box(s[t])
共享对照 S：w[0] = w[1] = softmax_in_box((s[0]+s[1])/2)
候选 J：w[0] = w[1] = softmax_in_box((s[0]+s[1])/2 + λ·(1-cos(h[0],h[1])))
z[t,b] = Σ_{p∈b} w[t,p] h[t,p]                      # 每期 64×64，cos 带 ε
u[b] = GELU(Linear(256,64)(concat(z0,z1,z1-z0,abs(z1-z0))))
v = Σ_b masked_softmax_b(Linear(64,1)(u[b])) · u[b]
logits = Linear(64,5)(v)
```

3. 三组有完全相同的 66,119 个可训练参数（769×64 + 65 + 257×64 + 65 + 65×5）。共享权重在时间交换时保持不变，`z1−z0` 变号；分类结果不强制反转，避免把硬编码规则当成学会方向。先仅用五类 CE。只有同一目标且明确可逆的样本，另做交换监督对照；该对照不混入首次结构比较。I 是参数匹配的简化基线，并非原论文 Perceiver。
4. 防止 J 放大错位：对训练设定的轻微平移、强度变化、同片重复、两期顺序交换做压力测试。同片仅检查有无虚报变化；换患者、打乱空间对应只检查敏感性，不给它们硬套临床标签。无共同有效箱计不可评并保留在总分母。
5. 后接 Qwen 时分开投影两个 `z` 序列到实测语言嵌入宽度 H，保留箱坐标和时间标记，最多 128 个视觉向量。先比无报告、真实 T0、空报告和同序列错患者报告，固定提示其余部分。先训练连接投影，再单独验证 4B LoRA。训练仅监督输出的状态行与有证据的变化句。状态、正文与参考方向三方分别比较，避免两者一起错还得高分。缺多序列或完整报告监督时不声称做成完整报告生成。

## 3. RSI 加在哪里

[RSIMed §3、附录 D](https://arxiv.org/html/2611.18646v1) 针对诊断，提出者冻结并通过历史反馈改变上下文，求解器先 SFT 再 RL。以下是针对 MRI 的改造，首轮只验证自适应任务构造，不声称复现 GRPO。

| 训练中发现的问题 | 下一轮可提议任务 | 验证与更新 |
|---|---|---|
| 同一病灶增大/缩小常混淆 | 检索训练集中有明确比较证据的同类病例，生成顺序相反的同目标配对题 | 私有验证器确认比较对象、唯一性与可逆性。只在图像题上交换，无原 T0 报告。按双向正确计分。 |
| 视觉判断正确，加入旧报告改错 | 同一对图像配真实、空白、错患者 T0 历史 | 校验患者与序列隔离。错历史只用于抗干扰，不构造假病历。记录净纠正数及错误历史改坏数。 |
| 状态行正确但正文方向相反 | 用训练证据生成方向一致性或改错题，保留稳定例 | 参考答案与部位只在评分端，核对是否出现方向矛盾或虚构；不确定题弃用，禁止模型自证。 |

每轮从训练内交叉预测统计错误类型，提出者只读取训练患者检索结果和历史，不接触验证/测试。记录父病例、题型、证据来源、拒绝原因和版本，先用固定模板，再比较冻结提出者动态构题。求解器更新小模块；课程序列固定、普通难例重采样与自适应构题使用等患者、步数、生成 token 和算力预算。记录构题开销。只提高错题抽样率应称难例挖掘。若没有新的有效题型或不胜过难例挖掘，删除 RSI 贡献主张。

## 4. 验证顺序与停线

- 开发：原 70/15/15 中仅 70 人训练，15 人验证，已看旧测试集不充当新盲测。先复核目标是否唯一、同序列能否支持变化；无人工复核，标明自动报告弱标签。锁定患者分组、训练种子 17/29/41、同一训练日程；一轮每人一次、10 轮、梯度累积 4，末组按实际人数归一，单配置每种子 180 次更新。训练 CE 权重按训练频次平方根倒数归一化，固定末轮评分。
- 最小结构对照：多数类、T1-only、两期分别全局汇总、I、S、J。固定五类 Macro-F1 与可逆非稳定病例双向均正确数为共同开发指标，另报逐类支持、召回、方向反转数、不可评比例与逐例得失。至少 2/3 种子共同指标都优于 I 和单期，且破坏对应后优势减弱，才推进；S 与 J 持平则选 S。若全都不行，先查时序标注、配准与编码器尺度。开发门槛不是显著性检验。
- 生成阶段以相同 4B 解码器、监督和 128 视觉向量补做独立 Perceiver 风格对照；与原版 14B 的差异单列。再做 `独立/配对 × 固定/自适应` 四格，加配对+普通难例挖掘。主张报告改进需单独验证病灶、部位、方向、遗漏及虚构，不能只报分类成绩。最终需要未参与开发的患者，按患者配对报告不确定性。
- 数据隔离：[上游训练脚本](https://github.com/jhuldr/BrainDiff/blob/e9f15f1051b06f8e739bd81070f91c7213ffe355/braindiff/src/braindiff/training/train_stage2.py#L5-L8) 明示训练使用 MR-RATE，不能默认其发布权重没见过我们的患者。先用原始预训练视觉编码器，记录预训练重叠未知风险；若采用 BrainDiff 发布权重，须核对训练名单或使用可验证隔离的外部队列。发布权重的重叠未知时只作描述性参照。预留 BrainTRACE 患者继续排除。

## 5. 单卡资源与下一道准入检查

| 项目 | 依据与决策 |
|---|---|
| 权重和许可 | [encoder.py:7–53](https://github.com/jhuldr/BrainDiff/blob/e9f15f1051b06f8e739bd81070f91c7213ffe355/braindiff/src/braindiff/models/encoder.py#L7-L53) 注释估算 `mlinslab/neurovfm-encoder` 约 273 MiB；`neurovfm-llm` 约 30 GB，默认连接器可能触发整库下载。只考虑前者的 config 与单个编码器，需先确认本人授权、许可和实际字节。不得调用默认下载流程。[模型许可](https://github.com/jhuldr/BrainDiff/blob/e9f15f1051b06f8e739bd81070f91c7213ffe355/MODEL_LICENSE) 不替代上游条款。 |
| 软件 | [官方说明](https://github.com/jhuldr/BrainDiff/blob/e9f15f1051b06f8e739bd81070f91c7213ffe355/README.md) 要求兼容的 FlashAttention 和 NeuroVFM；Rad-Δ 另发，RadGraph-XL 有独立环境约束。先只读检查已有环境；不向共享 vLLM 安装任何包。不假定原版多卡脚本、28 workers 或依赖能原样复用。 |
| 缓存 | 单序列双期 BF16 末层 `2×2016×768×2` = 6,193,152 字节/对；70 人约 413.4 MiB，100 人约 590.6 MiB。加约 273 MiB 编码器，100 人算例约 864 MiB，不含环境、临时副本和日志。四序列成本约四倍（仅缓存），不作首轮。序列、坐标、掩码、预处理及权重哈希随缓存记录。 |
| 资源边界 | 沿用项目总量 10 GB、另留 2 GB 项目余量、`/data` 余量至少 50 GB，下载另计。单独核查依赖、缓存、临时峰值，超限则流式或停止。仅 GPU 0，空闲与 UUID 复核后才可单例串行；先测冻结前向，再释放塔、训练头。13 GiB 分配器上限，设备占用达 16 GiB、剩余低于 8 GiB、温度达 85°C 或出现别的计算进程即停止本任务。参数和缓存估算不是训练显存实测。 |

下一步仅做编码器授权和环境核验，再用一例验证坐标变换、顺反序交换、峰值和耗时。通过后才排 70 人缓存。暂不启动新下载、训练或服务。
