# 可变比特率神经场

> 原论文：*Variable Bitrate Neural Fields*
> 作者：Towaki Takikawa, Alex Evans, Jonathan Tremblay, Thomas Müller, Morgan McGuire, Alec Jacobson, Sanja Fidler（NVIDIA；多伦多大学；ROBLOX；Adobe Research）
> 发表：SIGGRAPH 2022 Conference Proceedings；arXiv:2206.07707
> 说明：本文为中文精读版，公式保留原始 LaTeX，插图为原论文图片（本地提取）。

## 摘要

标量场与向量场（如有符号距离场、辐射场）的神经近似已成为准确、高质量的表示。当前 SOTA 通过从**可训练特征网格**查找来条件化神经近似，让小型高效网络承担部分学习任务；但这些特征网格相比独立网络模型往往显著增加内存消耗。本文提出一种**字典方法**压缩此类特征网格：内存占用最多减少 $100\times$，并允许对核外流式传输有用的多分辨率表示。我们把字典优化表述为**向量量化自编码器（vector-quantized auto-decoder, VQ-AD）**问题，能在无直接监督、拓扑与结构动态变化的空间中端到端学习离散神经表示。代码见 https://github.com/nv-tlabs/vqad。

## 1 引言

基于坐标的 MLP 已成为图形学的有力工具（视图合成、辐射缓存、几何表示等）。与像素图像、体素等离散信号表示不同，神经场用连续参数化函数（接收坐标、输出颜色/占据等向量）直接逼近连续信号。**特征网格方法**把坐标嵌入高维空间（通过查表），把信号表示的复杂性从 MLP 转移到特征网格（稀疏网格或哈希表），从而实现交互级渲染与训练。但这些方法需要高分辨率特征网格才能达到好质量，在内存/存储/带宽受限的图形系统中不够实用。

除紧凑性外，形状表示还希望动态适应数据的空间复杂度、可用带宽与期望细节级别。本文提出 VQ-AD 直接为信号学习压缩的特征网格，无需直接监督；表示支持**渐进式、可变比特率的数据流传输**，能按可用带宽或细节级别调整质量；端到端的压缩感知优化显著优于典型向量量化方法。

![图 1：压缩的流式细节层级。用 VQ-AD 把 3D 信号紧凑编码进层级表示，用于渐进流式传输与 LOD。](figures/09_VariableBitrateNeuralFields_Takikawa2022/ar5iv/web_001.png)

## 2 相关工作

（涵盖图形学中的压缩、体素/网格压缩、层级细节 LOD、神经场压缩等，此处从略。）

## 3 方法：向量量化自编码器（VQ-AD）

核心思想是把 bulky 的特征向量替换为对**学到的码本（codebook）的索引**：在 NGLOD 等工作中每个特征向量占 512 位，而本文用几位的码本索引替代。索引、码本与解码器 MLP 联合训练。推理时每个网格顶点存一个紧凑的 $b$ 位编码，索引到小码本；训练时索引操作不可微，故用"软索引"：把索引替换为宽度 $2^b$ 的向量 $C_i$，经 softmax $\sigma$ 后与整个码本相乘，可微；推理时通过 argmax 转回硬索引。

用 auto-decoder 框架（只显式构造解码器 $f_{\gamma^{-1}}$），并定义可微前向映射算子 $F$ 把信号提升到另一个域：对辐射场，感兴趣信号 $u_x$ 是体密度与全光颜色，监督在 2D 图像上，$F$ 即一个可微渲染器。特征网格 $Z\in\mathbb{R}^{m\times k}$（$m$ 为网格大小、$k$ 为特征维），坐标 $x$ 处用三线性插值查询局部嵌入，送入 MLP $\psi$ 重建连续信号，再经 $F$ 与训练图像像素 $y$ 比较优化。

## 4 实验

通过压缩表示 NeRF 的特征网格评估：方法把存储减少两个数量级（如从 15207 kB 压到约 252 kB，约 60×），且视觉质量损失很小（PSNR 30.20 vs 31.31，无需熵编码）；展示可变比特率流式传输——收到前 10 kB 即可显示粗糙 LOD，随数据增加逐步细化；并展示在 SDF 几何压缩、压缩细节层级（mip 层级）上的效果。与事后 k-means 向量量化相比，端到端压缩感知优化显著更优。

![图 2：特征网格压缩。未压缩 NeRF 特征网格 15207 kB；本文方法压缩约 60× 至 252 kB，视觉影响极小。](figures/09_VariableBitrateNeuralFields_Takikawa2022/ar5iv/web_002.png)

![图 4：事后向量量化 vs. 学习型向量量化的对比。](figures/09_VariableBitrateNeuralFields_Takikawa2022/ar5iv/web_003.png)

![图 5：压缩几何。VQ-AD 压缩 NGLOD 风格的有符号距离场。](figures/09_VariableBitrateNeuralFields_Takikawa2022/ar5iv/web_004.png)

![图 7：压缩的细节层级。从左到右为不同 mip 层级。](figures/09_VariableBitrateNeuralFields_Takikawa2022/ar5iv/web_006.png)

## 5 结论

VQ-AD 把特征网格压缩为可学习的紧凑码本索引，内存最多减少 $100\times$，支持多分辨率、可变比特率的渐进流式传输，并在 NeRF/SDF 上以较小质量损失换取两个数量级的存储节省，适用于内存、存储与带宽受限的图形系统。

> 原始论文 PDF：`09_VariableBitrateNeuralFields_Takikawa2022.pdf`；完整英文底稿：`09_VariableBitrateNeuralFields_Takikawa2022_latex.md`。
