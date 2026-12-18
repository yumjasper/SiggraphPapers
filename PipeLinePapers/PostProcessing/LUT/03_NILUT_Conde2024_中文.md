# NILUT：用于图像增强的条件神经隐式 3D 查找表

> 原论文：*NILUT: Conditional Neural Implicit 3D Lookup Tables for Image Enhancement*
> 作者：Marcos V. Conde, Ules Mangya, Radu Timofte 等（AAAI 2024；德国维尔茨堡大学）
> 发表：The 38th Annual AAAI Conference on Artificial Intelligence (AAAI-24)；arXiv:2306.11920
> 说明：本文为中文精读版，公式保留原始 LaTeX，插图为原论文图片（本地提取）。

## 摘要

3D 查找表（3D LUT）是图像增强的关键组件，现代图像信号处理器（ISP）在相机渲染管线中对其有专门支持。相机通常提供多种"照片风格"，每种风格由一张手工设计的 3D LUT 得到。现有的 3D LUT 学习与使用方法虽然很快，但**内存效率不高**，因为需要存储多张 3D LUT；受此及其他实现限制，它们在移动设备上并不普及。本文提出 **NILUT（Neural Implicit LUT）**：一种由神经网络参数化的、隐式定义的连续 3D 色彩变换。我们证明 NILUT 能精确模拟真实 3D LUT；而且一个 NILUT 可以扩展为在单一网络中编码多种风格，并能隐式地在风格间混合。该方法内存高效、可控，可与包括学习型 ISP 在内的既有方法互补。

## 1 引言

相机 ISP 中的 3D LUT 让工程师/摄影师定义丰富的色彩变换，但在手机上部署面临两大限制：一是内存限制（一张 33 维 3D LUT 约 107K FP 参数，多个 LUT 在 NPU 等移动芯片上难以同时载入）；二是 Zeng 等人的 CUDA 三线性插值等操作不被 PyTorch Mobile / TFLite 支持。NILUT 用神经网络隐式表示 LUT，天然可微、支持端到端学习、便于在移动 NPU 上即插即用地部署，并能用一个紧凑网络处理多种风格。

## 2 相关工作

### 2.1 用于色彩操纵的 3D LUT

3D LUT 通过离散 3D 格点稀疏采样来近似非线性 3D 色彩变换，通常定义为映射 $\phi$：输入颜色 $\mathbf{I}=[r,g,b]$ 映射为 $\mathbf{I}'=[r',g',b']$：

$$
\phi:\mathbb{R}^{3}\mapsto\mathbb{R}^{3}\quad\phi(\mathbf{I})=\mathbf{I}'.
\tag{1}
$$

格点回归（lattice regression）等方法用正则化从稀疏样本参数化 LUT；近期深度学习方法学习 LUT 参数与插值/采样策略以做色彩增强。例如 Zeng 等人学习 3 个 3D LUT 参数并做逐图融合；Wang 等人加入空间混合实现空间可变的 3D LUT；AdaInt 改进 LUT 内的采样策略；还有工作把分量相关的子变换学成 1D/3D LUT。与这些关注传统 LUT 及其插值机制的方法不同，NILUT 的目的是**用神经网络提供 3D LUT 的功能**，以更好地兼容基于 NPU 的硬件，并在同一网络中编码多种风格。

### 2.2 ISP 与图像增强

近年多数低层视觉任务因深度学习取得显著进展（去噪、去模糊、超分、增强等），这些任务大多是现代手机 ISP 的关键阶段。端云协同的端到端学习 ISP 也取得可喜结果，手机制造商纷纷集成 NPU。但前述方法多运行在 V100 等消费级 GPU 上，受内存与算力限制难以直接部署到手机。NILUT 正是为现代学习型 ISP 与图像增强管线设计的即插即用模块。

### 2.3 隐式神经表示（INR）

INR（又称坐标网络）用 MLP 对信号过拟合，把信号参数化为连续函数：把源域坐标 $\mathcal{S}$ 映射到目标值 $\mathcal{T}$：

$$
\Phi:\mathbb{R}^{2}\mapsto\mathbb{R}^{3}\quad\mathbf{x}\to\Phi(\mathbf{x})=[r,g,b],
\tag{2}
$$

$\Phi$ 为学到的 INR 函数。该函数行为类似查找表（式 1），但连续、可微、可学习。NILUT 把 INR 的新应用落在"两种色彩表示之间的映射"上。

## 3 神经隐式 LUT

我们的目标是在 RGB 色彩空间学习 3D 变换，即把 $\mathbb{R}^3$ 坐标（颜色值 $\mathbf{I}$）从源域 $\mathcal{S}$ 映射到目标域 $\mathcal{T}$（均为 3D）。希望得到一个连续函数 $\Phi$，满足：

$$
\Phi:\mathbb{R}^{3}\mapsto\mathbb{R}^{3}\quad\Phi(\mathbf{I})\in[0,1]^{3},\qquad
\Phi(\mathbf{I})\approx\phi(\mathbf{I}),\qquad
\nabla\Phi\approx\nabla\phi.
\tag{3,4,5}
$$

即 $\Phi$ 既要拟合真实 LUT 的输出，也要拟合其梯度。把 RGB 空间表示为颜色像素集合 $\mathcal{X}=\{x_i\}$（完整 8-bit RGB 空间共 $256^3\approx1678$ 万元素）。通过最小化下式学习连续表示 $\Phi$：

$$
\mathcal{L}=\sum_i\|\Phi(x_i)-\phi(x_i)\|_1,
\tag{6}
$$

其中 $\phi$ 为真实 3D LUT。$\Phi$ 即为 3D LUT 的隐式神经表示，可写为：

$$
\begin{aligned}
\Phi(x)&=\mathbf{W}_n(\varsigma_{n-1}\circ\varsigma_{n-2}\circ\dots\circ\varsigma_0)(x)+\mathbf{b}_n,\\
\varsigma_i(x_i)&=\alpha(\mathbf{W}_i\mathbf{x}_i+\mathbf{b}_i),
\end{aligned}
\tag{7}
$$

其中 $\varsigma_i$ 为网络各层（含权重矩阵 $\mathbf{W}$ 与偏置 $\mathbf{b}$），$\alpha$ 为非线性激活。研究了三种网络：(i) 简单 ReLU-MLP / Tanh-MLP；(ii) SIREN；(iii) 残差 MLP（MLP-Res）。SIREN 有实现缺点（不能用 INR 加速技术、自定义激活不被移动加速器支持）。MLP-Res 假设 3D LUT 不做剧烈色彩变化（如红变蓝），而是通过输入/输出 RGB 间的合理位移（残差）操纵颜色，这既有助于在无变化区域正则化 MLP，消融实验也证明是好策略。

![图 1：NILUT 用一个表示编码多个 3D LUT，并能隐式地在"风格"间混合。](figures/03_NILUT_Conde2024/ar5iv/web_001.png)

### 条件神经 LUT（CNILUT）

进一步扩展表示以建模更复杂的色彩关系：

$$
\Psi:\mathbb{R}^{3+m}\mapsto\mathbb{R}^{3}\quad\Psi(\mathbf{z})=\mathbf{I}',
\tag{8}
$$

其中 $\mathbf{z}=[\mathbf{I},\mathbf{c}]$ 是输入 RGB 强度 $\mathbf{I}$ 与条件向量 $\mathbf{c}\in\mathbb{R}^m$（用 one-hot 编码 $m$ 种风格或 LUT）的拼接。连续函数 $\Psi$ 在条件 $\mathbf{c}$ 下把 $\mathbf{I}$ 映射到 $\mathbf{I}'$，即条件神经隐式 LUT，是比 NILUT（$\Phi$）更通用、更强大的表示。通过修改条件向量的值，CNILUT 还能在不同风格间隐式混合，无需额外计算成本。

![图 3：上：传统 3D LUT 框架，各 LUT 单独存储处理；下：CNILUT 新框架，输入图像与风格 one-hot 条件向量，用单一网络选择多风格并隐式混合。](figures/03_NILUT_Conde2024/ar5iv/web_003.png)

### 讨论

- 以往学习 3D LUT 的方法在普通 GPU 上快速且保真，但神经网络（NILUT）无法超越查找操作的效率；然而在移动场景下，多张 33 维 LUT 的内存占用与不被移动端框架支持的插值，恰恰是 NILUT 的优势所在。
- NILUT 天然可微、支持端到端学习、即插即用，可作为移动端图像处理管线的模块。
- 作为新表示，CNILUT 的条件特性让单一紧凑网络处理多种风格：一个 NILUT 可模拟五张真实 3D LUT 的变换，且能在推理时混合风格。

## 4 实验

学习完整 8-bit RGB 空间的 3D LUT 需 $256^3=1678$ 万种输入/输出颜色，把它们组织为 $4096\times4096\times3$ 的 RGB map（Halds）。用 Photoshop 与摄影师设计的真实 3D LUT 处理这些 map 得到监督 $\phi(x_i)$。训练时不需要自然图像，只需对应的 RGB map。对比了 ReLU/Tanh-MLP、SIREN、MLP-Res 等架构，评估其拟合真实 LUT 的精度、收敛速度与风格混合能力，并展示了在移动设备（NPU）上基于 CNILUT 的图像增强应用。

![图 4：从左到右：原始 RGB map、"Cyberpunk" 3D LUT 输出、"Nightcolors" 风格 3D LUT 输出。](figures/03_NILUT_Conde2024/ar5iv/web_004.png)

![图 6：不同架构（神经元数 N、层数 L）达到目标精度所需训练步数的收敛研究。](figures/03_NILUT_Conde2024/ar5iv/web_017.png)

![图 11：左：基于 CNILUT 的移动设备图像增强应用样例；右：在移动端 NPU 上的部署示意。](figures/03_NILUT_Conde2024/ar5iv/web_033.png)

## 5 结论

NILUT 用隐式神经网络参数化连续 3D 色彩变换，能精确模拟真实 3D LUT，并用单一网络编码多种风格、支持隐式混合。它内存高效、可微、移动端友好，为 3D LUT 在手机 ISP 上的应用提供了新范式。

> 原始论文 PDF：`03_NILUT_Conde2024.pdf`；完整英文底稿：`03_NILUT_Conde2024_latex.md`。
