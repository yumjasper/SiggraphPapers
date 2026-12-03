# DreamActor-M2: Universal Character Image Animation via Spatiotemporal In-Context Learning

> SIGGRAPH 2026（Conference Papers）
> 作者：Mingshuang Luo（字节跳动智能创作 / 中科院计算所）、Shuang Liang、Zhengkun Rong、Yuxuan Luo（Project Lead）、Tianshu Hu（字节跳动，通讯）、Ruibing Hou（中科院计算所，通讯）、Hong Chang（中科院计算所 / 国科大）、Yong Li（东南大学）、Yuan Zhang、Mingyuan Gao（字节跳动）
> arXiv: 2601.21716（2026-01-29）　DOI: 10.1145/3799902.3811114
> 项目页: https://grisoon.github.io/DreamActor-M2/
> 中文全文翻译：[DreamActor-M2_中文翻译.md](DreamActor-M2_中文翻译.md)
> 原文链接：[arXiv:2601.21716](https://arxiv.org/abs/2601.21716)、[ACM DOI](https://doi.org/10.1145/3799902.3811114)
> 本地材料：[原文 PDF](DreamActor-M2_Universal%20Character%20Image%20Animation%20via%20Spatiotemporal%20In-Context%20Learning.pdf)、[项目页 HTML](908094d5cc_page.html)、[links.json](links.json)、论文配图见 `assets/` 目录

---

## 一句话总结

把角色图像动画中的"运动条件注入"重新表述为 in-context learning：不再设计复杂的 pose 注入模块，而是把驱动信号和参考图在时空维度上直接拼成一个统一输入序列，先做 pose-based 版本，再用它自举产生伪配对数据，最终训练出不依赖显式骨架的端到端 RGB 驱动模型。

---

## 一、导师导读：这篇的定位

这篇是 DreamActor-M1（字节 2025）的续作，属于"人像动画 / 角色动画"这条线上的工业级工作，来自字节智能创作团队。它的核心主张有两层，你要分开看：

- 方法层：motion injection 不要再搞 channel-wise / cross-attention 那套，直接 spatial + temporal concatenation，让预训练视频基座（Seedance 1.0）把运动当作视觉上下文来理解。这个思路和 LLM/VLM 里的 ICL 是同构的，工程上也更干净。
- 数据层：为了摆脱 pose estimator，用一个已经训好的 pose-based 模型去"造"伪配对数据，再自举训练端到端模型。这是 knowledge distillation 的一种变体，作者称是"该领域首个完全端到端的方案"。

这篇的写法偏工业论文：贡献清晰、实验充分、benchmark 自建。你要学的是它如何组织"方法动机—数据合成—评测体系"这套闭环。

---

## 二、问题定义与两大痛点

> 先直观感受一下这篇论文要做的事：把一段驱动视频里的动作，迁移到任意参考角色（真人、动物、卡通、物体）身上，并保持身份一致。

![图1 四个泛化维度：镜头类型、参考角色、驱动角色与多人场景](assets/fig1-teaser.png)

任务：给定一张静态参考图 I_ref 与一个驱动序列（2D 骨架序列或原始视频），合成高保真视频，要求身份（identity）保持一致、运动（motion）忠实复现。

作者指出既有方法的两大结构性缺陷：

痛点一：运动注入策略存在"see-saw"效应。

- pose-aligned channel-wise 注入（AnimateAnyone、UniAnimate-DiT、MimicMotion 一类）：严格空间对齐保证运动一致性，但 pose 编码携带了体型、肢体长度等结构先验，造成 shape leakage，驱动信号的体型会污染参考身份。
- cross-attention 注入（MTVCrafter、Animate-X 系列）：先把运动压缩成 latent 再注入，解耦好一些，但压缩过程丢弃细粒度时序细节，导致动作在时序或解剖学上不自然。
- 时间维拼接（TIC-FT 一类）：沿时间轴拼接条件帧与目标帧，利用 backbone 的时序建模能力，但缺少逐帧空间对应，细粒度运动细节和重建质量下降。

一句话：空间注入伤身份，通道压缩伤运动，时间拼接伤细节。

痛点二：过度依赖显式 pose 先验。

pose estimator（如 SMPL 拟合、全身姿态估计）在以人为中心的复杂动态下本身易错，更关键的是对非人形角色（卡通、动物）本质上无法泛化。已有隐式运动表示的工作要么训练时仍依赖 pose 派生监督（X-UniMotion），要么需要昂贵的 per-video 微调（FlexiAct 的频率感知嵌入）。

---

## 三、方法

### 3.1 基座与预备

基于 LDM 框架，VAE 编码 $\mathbf{z}=\xi(I)$，标准去噪目标（Eq. 1）：

$$
\mathcal{L}=\mathbb{E}_{\mathbf{z}_t,c,\epsilon,t}\left[\left\|\epsilon-\epsilon_{\theta}(\mathbf{z}_t,c,t)\right\|_{2}^{2}\right]
$$

backbone 选 Seedance 1.0（MMDiT 架构，原生支持多模态、多任务视频生成）。这是关键选择：基座的多模态条件能力被直接复用，而不是外挂控制模块。

### 3.2 核心：时空 in-context 注入

构造统一输入序列 $\mathbf{C}\in\mathbb{R}^{T\times H\times 2W\times 3}$（Eq. 2）：

$$
\mathbf{C}[t]=
\begin{cases}
I_{\mathrm{ref}}\oplus\mathbf{D}[t], & t=0,\\
\mathbf{0}\oplus\mathbf{D}[t], & t>0.
\end{cases}
$$

其中 $\oplus$ 表示沿宽度轴的空间拼接，$\mathbf{0}$ 是与 $I_{\mathrm{ref}}$ 同尺寸的零图像。

![方法总览：时空上下文注入与两条训练路径](assets/fig2-overview.png)

- 第一帧做成"混合锚点"：左半是参考身份，右半是第一帧运动信号。这同时提供了身份锚定与运动起点。
- 后续帧左半是空白，只保留运动信号，避免身份信息在时序上反复强化导致 copy 现象。
- 掩码设计：运动掩码 M_m 全 1（突出运动区域），参考掩码 M_r 仅第一帧为 1（标识身份来源）；二者空间拼接得 M = M_r ⊕ M_m。
- 合成视频 C 经 3D VAE 投影为 latent 序列 Z，再与噪声 latent Z_noise、掩码 M 做通道拼接，作为 DiT 的完整输入。

这个设计的精妙之处在于：没有 lossy 压缩，没有额外 encoder，模态鸿沟靠"让运动信号在视觉上看起来像上下文"来跨越。

### 3.3 Pose-based 版本

自监督范式：给定视频 V，提取 pose 序列 P 作驱动信号，取首帧 I_ref = V[0] 作参考，训练目标是重建原视频 V。

Pose 增强（对抗 shape leakage 的两把刀）：

- 随机骨长缩放：把骨骼按解剖学分段分组，随机缩放（实现细节：U(0.8, 1.2)，作用于 30% 样本）。扰动肢体比例但保持关节连通性与时序运动模式，从而把结构先验与运动动态解耦。
- 基于包围盒的归一化：以一段 clip 内所有关节的包围盒为参照归一化关节坐标，去除绝对空间依赖，得到尺度不变的 pose 表示。

文本引导（补偿增强带来的语义损失）：

- 用 MLLM（Gemini 2.5）把驱动视频解析为运动语义 T_m（如 "a person is waving both hands"），把参考图解析为外观语义 T_a（如 "a gray bird with colorful feathers"）。
- 再用 LLM 融合成面向目标的 prompt T_fusion（如 "a gray bird with colorful feathers, is waving its wings"）。这个融合 prompt 作为高层语义先验，弥补低层 pose 被扰动后丢失的细节（例如"祈祷"手势中交握的双手）。

LoRA 微调：

- 冻结 backbone，只在前馈层（feed-forward）插入 LoRA，rank = 256。
- 文本分支不参与适配，以保持语义对齐的稳定性。
- 这是典型的 plug-and-play 定制，计算开销极小。

### 3.4 端到端训练范式（自举数据合成）

两阶段：数据合成与质量过滤 → 模型优化。

数据合成：

$$
\mathbf{V}_o=\mathcal{M}_{\mathrm{pose}}\left(\mathbf{P}_{\mathrm{src}},I_o\right)
\tag{3}
$$

以驱动视频 $\mathbf{V}_{\mathrm{src}}$ 的姿态序列 $\mathbf{P}_{\mathrm{src}}$ 与参考图 $I_o$ 输入已训好的 pose-based 模型，得到保持 $\mathbf{V}_{\mathrm{src}}$ 运动动态但换上 $I_o$ 身份的合成视频 $\mathbf{V}_o$，构成伪配对样本 $(\mathbf{V}_{\mathrm{src}},\mathbf{V}_o)$。

质量过滤双阶段：

- 自动打分：Video-Bench 打分，保留均分 > 4.5 的样本。
- 人工复核：检查驱动视频与生成视频之间的运动一致性，以及参考图与生成角色之间的身份保持。

最终得到 60,000 个高质量视频三元组。

模型优化：以 $\mathbf{V}_o$ 作驱动视频、$I_{\mathrm{ref}}=\mathbf{V}_{\mathrm{src}}[0]$ 作参考图，构成数据集（Eq. 4）：

$$
\mathcal{D}=\left\{\left(\mathbf{V}_o,I_{\mathrm{ref}},\mathbf{V}_{\mathrm{src}}\right)\right\}
\tag{4}
$$

每个三元组监督模型从 $(\mathbf{V}_o,I_{\mathrm{ref}})$ 重建 $\mathbf{V}_{\mathrm{src}}$。也就是说：让模型学会"从一段 RGB 视频里读出运动，把这套运动搬到参考身份上"。用 pose-based 模型 warm-start，继承显式姿态监督学到的运动先验，加速收敛。

### 3.5 训练配置

- 100,000 条网络采集人类视频，clip 长度随机 49~121 帧。
- 为让参考图到驱动序列的姿态过渡自然：训练时对每个 clip 首 1 秒的驱动信号做 mask，推理时前置 1 秒零帧（无运动信号）。
- 所有阶段 50,000 steps，batch size = 2，LoRA rank = 256，AdamW，lr = 5e-5，weight decay = 0.01。

---

## 四、AW Bench

动机：现有数据集不够用。人类动画数据集（如 TikTok 类、Dance 类）只覆盖人形；Animate-X / X++ 虽扩展到拟人角色，覆盖仍不足。

构成：100 段驱动视频 + 200 张参考图。

- 人类运动：覆盖面部、上半身、全身三个身体区域；儿童/青年/老年三个年龄段；舞蹈、日常活动等类别；包含跟拍与固定机位。
- 非人运动：猫、鸡、鹦鹉、猴子、猩猩等动物；汤姆猫、杰瑞鼠、土拨鼠、卡通外星人等动画角色。
- 参考图语料：类型分布与驱动语料同样丰富。
- 多主体场景：首次纳入 many-to-many 与 one-to-many 驱动，配多主体参考图。

![图3 AW Bench 驱动视频语料与参考图像语料示例](assets/fig3-AWbench.png)

这个 benchmark 本身是贡献之一：它把"universal"这个词变成了可测的东西。

---

## 五、评测指标

关键判断：跨身份动画场景没有 ground-truth 视频，所以 FID-FVD、FVD、CD-FVD 这类依赖 GT 对比的指标失效，且已有研究指出它们与人类判断不一致。因此采用 Video-Bench 的人对齐自动评测协议，四个感知维度：

- Imaging Quality（成像质量）
- Motion Smoothness（运动平滑度）
- Temporal Consistency（时序一致性）
- Appearance Consistency（外观一致性）

均为 1~5 分制，自动评测与人工评测同尺度。

---

## 六、结果

### 6.1 定量对比（Table 1）

AW Bench 测试集：60 组 human-to-human、40 组 human-to-cartoon。

| 方法 | 成像质量 | 运动平滑 | 时序一致 | 外观一致 | 人工:成像 | 人工:运动 | 人工:外观 |
|---|---|---|---|---|---|---|---|
| Animate-X++ | 3.45 | 3.42 | 4.15 | 3.21 | 3.18±0.23 | 2.95±0.29 | 2.86±0.34 |
| MTVCrafter | 3.71 | 3.81 | 4.02 | 3.53 | 3.35±0.26 | 3.26±0.28 | 3.07±0.36 |
| DreamActor-M1 | 4.17 | 3.92 | 4.21 | 4.06 | 3.96±0.21 | 3.72±0.26 | 3.54±0.31 |
| Wan2.2-Animate | 4.05 | 4.06 | 4.17 | 3.92 | 3.91±0.20 | 3.83±0.25 | 3.51±0.30 |
| Ours (Pose-based) | 4.68 | 4.53 | 4.61 | 4.28 | 4.23±0.19 | 4.18±0.24 | 4.12±0.28 |
| Ours (End-to-End) | 4.72 | 4.56 | 4.69 | 4.35 | 4.27±0.18 | 4.24±0.23 | 4.20±0.29 |

两个版本在所有自动指标上均领先；端到端版本全面优于 pose-based 版本。

### 6.2 与产品级系统的 GSB 主观对比（Fig. 5）

同测试集下，DreamActor-M2 与 Kling 2.6 整体持平并领先 +9.66%；相对 Kling-O1 领先 +43.66%，相对 Wan2.2-Animate 领先 +51.43%，相对 DreamActor-M1 领先 +57.04%。这个量级说明它在工业可用性上已经跨过了一个台阶。

### 6.3 定性结果

![图4 与当前 SOTA 方法的定性对比](assets/fig4-comparison_with_sota_vis.png)

- Fig. 4：从标准域内驱动到跨域迁移、多人场景。基线在身份保持与运动对齐上出现模糊；本文在体型保持、"比心"这类语义化手势、one-to-many 驱动上明显更稳（基线常出现结构崩坏）。
- Fig. 1 的四个泛化维度：镜头类型（Half2Full，即缺少下半身驱动信号时靠基座先验合成合理下半身动作并保持上半身同步）、参考角色类型（兔子、果汁瓶、柯南、皮卡丘）、驱动角色类型（Animal2Animal、Cartoon2Cartoon）、多主体（One2Multi、Multi2Multi）。

### 6.4 消融（Table 2，人工评测）

![图6 消融实验定性可视化](assets/fig6-ablation.png)

| 变体 | 成像质量 | 运动一致性 | 外观一致性 |
|---|---|---|---|
| Temp-IC（仅时间维注入） | 4.12 | 3.98 | 4.06 |
| w/o-PoseAug | 4.15 | 3.80 | 3.92 |
| w/o-TOTG | 4.21 | 3.85 | 4.08 |
| Ours (Pose-based) | 4.23 | 4.18 | 4.12 |

- 时空注入 vs 时间注入：整体质量更好，尤其手部等精细结构（Fig. 6a）。
- 去掉 pose 增强：生成质量与体型保持明显下降（Fig. 6b），说明增强对维持参考主体原始体型至关重要。
- 去掉 target-oriented text guidance：语义特定动作重建变差（Fig. 6c），验证 LLM 精炼 prompt 的作用。
- 端到端 vs pose-based：在 2D 关键点检测困难的场景（方向歧义、手部重叠）端到端版本更好（Fig. 6d）。这一点很重要，它说明端到端不只是省掉 estimator，而是规避了 estimator 的错误。

---

## 七、局限性

- 复杂交互偶尔失败，典型例子是两个角色互相绕转。根因是训练数据中运动轨迹交叉的样本稀缺。
- 未来计划整理更多含复杂多人交互的数据集。

伦理方面：涉及大量人物图像视频，存在被滥用于伪造视频的社会风险；作者声称现有检测工具可识别，并将严格限制核心模型与代码的访问。

---

## 八、导师点评

值得肯定的地方：

- "把条件当上下文"这个视角统一了三种注入方案的取舍，motivation 非常干净。Eq.2 那个 "首帧双拼 + 后续仅运动" 的构造，本质是给模型一个既锚定身份又不让其复读的输入布局，是这篇最值得记住的设计。
- 自举数据合成的思路（用 pose 版本造伪配对）是把"依赖 pose 监督"转化为"一次性 teacher"，这是很实用的工程闭环。
- AW Bench 把 universal 变成可评测的维度，包括 one-to-many 与 multi-to-multi，这个评测设计对后续工作有约束力。

需要质疑的地方：

- "首个完全端到端"的说法要谨慎。虽然训练时不需要 pose 标注，但 teacher 模型本身是 pose 监督训出来的，运动先验来源仍然锚定在骨架表示上。这是 distillation，不是从零学到的、与骨架表示无关的运动理解。
- 自举数据的分布上限由 teacher 决定：teacher 失败的模式（例如轨迹交叉）无法被学生超越。这正好对应了 limitation 里"两个角色绕转"的失败，逻辑上是自洽的，但也暴露了天花板。
- 评测全部落在 Video-Bench 的感知四维与人工偏好上，缺少几何层面（如关键点误差、3D 一致性）或物理合理性度量。对于"角色动画"这种既要像又要对的场景，感知分数不足以说明动作是否真的忠实。
- 身份保持与运动一致性的拆分评估偏弱，即 Table 1 中没有把 "shape leakage" 的量化指标单独拿出来，虽然这是全文的核心 motivation。

可延伸方向：

- 在自举流程里加入轨迹交叉的合成数据（例如程序化生成交叉轨迹），打破 teacher 的数据瓶颈。
- 引入显式的运动 tokenization（如 MTVCrafter 的 4D motion token）与 in-context 注入做对比，看能否互补。
- 把 Half2Full 这类不完整驱动信号的场景做成正式评测项：目前它只出现在定性展示里。

---

## 九、精读思考题

1. Eq.2 中第一帧采用 "I_ref ⊕ D[0]"，如果不做这个双拼、而是所有帧都是 "0 ⊕ D[t]"，会出现什么失败模式？请从注意力的角度解释。
2. 参考掩码 M_r 只在第一帧为 1，这个设计与 3D VAE 的时序感受野如何相互作用？如果换成每隔 N 帧置 1，会更好还是更差？
3. 骨长缩放只作用于 30% 样本、范围 U(0.8, 1.2)，这两个超参的取舍是什么？增强过强会伤什么？
4. 自举数据用 Video-Bench > 4.5 + 人工复核过滤，这种过滤会不会把 teacher 的偏好（例如某种风格化的动作）也一并固化进学生？如何设计实验验证？
5. 端到端版本在"关键点方向歧义、手部重叠"上优于 pose-based，这提示 motion 的隐式表示比显式骨架更鲁棒。那么显式骨架还剩什么价值？是否只作为冷启动？
6. AW Bench 只有 100 段驱动视频，规模偏小。你会如何扩充以覆盖轨迹交叉这类失败模式？

---

## 十、复现与延伸清单

- 基座：Seedance 1.0（MMDiT），闭源/需授权，这是复现的最大门槛。
- 可复现的替代方案：把 in-context 拼接策略迁移到开源 backbone（Wan2.1 / CogVideoX），保留 Eq.2 的输入构造与 LoRA 前馈层适配，验证结论是否可迁移。
- 关键实现细节：LoRA rank 256 仅插入 FFN、文本分支冻结、首 1 秒 mask + 推理前置 1 秒零帧。
- 自举流程需要：一个可用的 pose-based teacher、Video-Bench 打分、人工复核成本（6 万条三元组的人工过滤是隐性成本）。
- 评测：Video-Bench 四维 + 成对偏好用户研究 + GSB。