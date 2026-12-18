# 学习图像自适应的 3D 查找表以实现实时高性能照片增强

> 原论文：*Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time*
> 作者：Hui Zeng, Jianrui Cai, Lida Li, Zisheng Cao, Lei Zhang（香港理工大学；DJI）
> 发表：IEEE TPAMI；arXiv:2009.14468
> 说明：本文为中文精读版，公式保留原始 LaTeX，插图为原论文图片（本地提取）。

## 摘要

近年来，基于学习的方法在增强照片色彩与色调方面越来越流行。然而，许多现有的照片增强方法要么效果不理想，要么消耗过多的计算与内存资源，阻碍了它们在高分辨率图像（通常超过 1200 万像素）上的实际应用。本文学习**图像自适应的三维查找表（3D LUT）**以实现快速而稳健的照片增强。3D LUT 广泛用于调整照片的色彩与色调，但通常需要人工调校并固定在相机成像管线或照片编辑工具中。据我们所知，本文首次提出用成对（paired）或非成对（unpaired）学习从标注数据中学习 3D LUT。更重要的是，所学习的 3D LUT 具有图像自适应性，可灵活地进行照片增强。我们以端到端方式同时学习多个**基础 3D LUT** 和一个**小型 CNN**：该 CNN 作用于输入图像的下采样版本，预测内容与权重，将多个基础 LUT 融合为一个图像自适应的 LUT，用于高效变换源图像的色彩与色调。模型参数量不到 60 万，在单块 Titan RTX GPU 上处理 4K 图像耗时不到 2 ms。在保持极高效率的同时，模型在 PSNR、SSIM 与色差指标上均大幅超越当时的 SOTA 方法。

## 1 引言

数码相机成像流程中，需要通过曝光补偿、色相/饱和度调整、色彩空间转换、色调映射与伽马校正等级联模块来提升输出照片的感知质量。这些模块通常由经验丰富的工程师手动调节，费时费力；相机输出的图像往往还需要后期润饰。因此，学习一个能够鲁棒、高效地增强各种场景下图像的自动照片增强模型，具有强烈的现实需求。

自动照片增强的研究由 MIT-Adobe FiveK 数据集的收集开启：Bychkovsky 等人从输入/输出图像对中提取手工特征并训练回归模型预测用户的调整；Yan 等人进一步学习排序模型，把色彩增强分解为一系列顺序操作。但照片润饰是复杂且内容相关的任务，手工特征表示能力有限，难以获得理想的增强效果。

随着深度学习发展，深度增强方法层出不穷，可分为两类：第一类学习输入与输出图像间的**稠密逐像素映射**或逐像素变换，但计算和内存开销过大（例如 4800 万像素的 48MP 图像，仅存一张 float32 RGB 图就要 0.54 GB，处理需数千亿 FLOPs 和 20 GB 以上内存）；第二类训练深度网络预测一组预定义增强算子/映射曲线的概率或参数，用低分辨率输入预测高分辨率图像的增强方式。

本文属于基于 3D LUT 的物理模型类方法，但与之不同的是：3D LUT 用查找和三线性插值实现颜色变换，速度极快；而我们进一步让 LUT 具备**图像自适应性**与**数据驱动学习**能力。

## 2 相关工作

（涵盖自动照片增强、基于 LUT 的色彩编辑，以及双边网格/局部仿射变换等相关思路，此处从略，重点见方法章节。）

## 3 方法

### 3.1 3D LUT 与三线性插值

![图 1：所提出的图像自适应照片增强方法框架。方法学习多个基础 3D LUT 与一个 CNN 权重预测器。](figures/01_ImageAdaptive3DLUT_Zeng2020/ar5iv/web_001.png)

![图 2：(a) 包含 4³ 个元素的 3D LUT；(b) 单个输入的三线性插值示意。](figures/01_ImageAdaptive3DLUT_Zeng2020/ar5iv/web_002.png)

3D LUT 中的颜色变换由**查找（lookup）**与**三线性插值（trilinear interpolation）**两个基本操作完成。给定输入 RGB 颜色 $\{r^{I}_{(x,y,z)},g^{I}_{(x,y,z)},b^{I}_{(x,y,z)}\}$，通过查找确定其在 3D LUT 晶格中的位置 $(x,y,z)$：

$$
x=\frac{r^{I}_{(x,y,z)}}{s},\ y=\frac{g^{I}_{(x,y,z)}}{s},\ z=\frac{b^{I}_{(x,y,z)}}{s},
\tag{1}
$$

其中 $s=\frac{C_{\max}}{M}$，$C_{\max}$ 为最大颜色值，$M$ 为每个通道的采样数。确定位置后，用其周围最近的 8 个元素做三线性插值得到输出 RGB。令 $i=\lfloor x\rfloor,\ j=\lfloor y\rfloor,\ k=\lfloor z\rfloor$（$\lfloor\cdot\rfloor$ 为向下取整），并令 $d_{x}=\frac{r^{I}_{(x,y,z)}-r^{I}_{(i,j,k)}}{s}$、$d_{y}=\frac{g^{I}_{(x,y,z)}-g^{I}_{(i,j,k)}}{s}$、$d_{z}=\frac{b^{I}_{(x,y,z)}-b^{I}_{(i,j,k)}}{s}$。对 $c\in\{r,g,b\}$，输出为：

$$
\begin{aligned}
c^{O}_{(x,y,z)}={}&(1-d_x)(1-d_y)(1-d_z)c^{O}_{(i,j,k)}+d_x(1-d_y)(1-d_z)c^{O}_{(i+1,j,k)}\\
&+(1-d_x)d_y(1-d_z)c^{O}_{(i,j+1,k)}+(1-d_x)(1-d_y)d_z c^{O}_{(i,j,k+1)}\\
&+d_x d_y(1-d_z)c^{O}_{(i+1,j+1,k)}+(1-d_x)d_y d_z c^{O}_{(i,j+1,k+1)}\\
&+d_x(1-d_y)d_z c^{O}_{(i+1,j,k+1)}+d_x d_y d_z c^{O}_{(i+1,j+1,k+1)},
\end{aligned}
\tag{2}
$$

上述三线性插值是可微的，容易推导对 $c^{O}_{(i,j,k)}$ 的梯度；且每个输入的插值彼此独立，非常适合 GPU 并行。

### 3.2 学习图像自适应的 3D LUT

传统 3D LUT 增强有两个主要局限：一是 LUT 多为手工设计、费时费力；二是一个 LUT 只能提供固定变换，难以适应不同场景。一种直觉方案是训练分类器做场景分类，再对不同图像使用不同 LUT：设学到 $N$ 个 LUT $\{\phi_n\}_{n=1,\dots,N}$，分类器输出概率 $\{p_n\}$，硬投票选择为

$$
q=\phi_i(x),\quad \text{s.t.}\ i=\arg\max_n\{p_n\}.
\tag{3}
$$

但硬投票有三个缺点：难以把众多场景归为有限类、需要大量 LUT 覆盖各种场景、分类器与 LUT 独立训练导致协作非最优（分类错误会使结果很差）。

本文采用更有效的方式：**联合学习少量基础 3D LUT $\{\phi_n\}$ 与一个小 CNN $f$**，由 CNN 为每个 LUT 预测权重。对输入图像 $x$，最终输出为：

$$
q=\sum\nolimits_{n=1}^{N} w_n\,\phi_n(x),
\tag{4}
$$

其中 $\{w_n\}=f(x)$ 是 CNN 输出的内容相关权重。由于像素是用三线性插值独立变换的，式 (4) 可化简为：

$$
q=\Big(\sum\nolimits_{n=1}^{N} w_n\,\phi_n\Big)(x).
\tag{5}
$$

即可以先把多个 LUT 按权重融合成一个图像自适应 LUT，再只做一次三线性插值，从而大幅提升高分辨率处理速度。学习目标为：

$$
\min_{f,\phi_n}\ \mathcal{L}(q,y),
\tag{6}
$$

其中 $\mathcal{L}$ 为作用在输出 $q$ 与目标 $y$ 之间的损失与正则项。

CNN 权重预测器只需理解图像的全局上下文（亮度、色彩、色调），因此只用下采样到 $256\times256$ 的输入，大幅节省算力。其结构为 5 个卷积块 + 1 个 dropout + 1 个全连接层，每个卷积块含卷积层、Leaky ReLU、InstanceNorm，dropout 率 0.5；当 $N=3$ 时 CNN 仅约 269K 参数。

### 3.3 学习准则

**成对学习（paired）**：当有 $T$ 对输入-目标图像 $\{x_t,y_t\}$ 时，直接用 MSE 损失：

$$
\mathcal{L}_{mse}=\frac{1}{T}\sum\nolimits_{t=1}^{T}\|q_t-y_t\|^2.
\tag{7}
$$

**非成对学习（unpaired）**：把多个 3D LUT 与 CNN 权重预测器视为生成器 $G$，另引入判别器 $D$（结构与权重预测器相同，去掉 InstanceNorm 与 dropout，FC 输出维度设为 1）。生成器损失：

$$
\mathcal{L}_{G}=\mathbb{E}_{x}[-D(G(x))]+\lambda_1\mathbb{E}_{x}[\|G(x)-x\|^2],
\tag{8}
$$

其中 $-D(G(x))$ 促使生成器欺骗判别器，$\|G(x)-x\|^2$ 保证输出与输入内容一致，$\lambda_1=1000$。判别器损失：

$$
\mathcal{L}_{D}=\mathbb{E}_{x}[D(G(x))]-\mathbb{E}_{y}[D(y)]+\lambda_2\mathbb{E}_{\hat{y}}[(\|\nabla_{\hat{y}}D(\hat{y})\|_2-1)^2],
\tag{9}
$$

第三项为梯度惩罚以稳定训练，$\lambda_2=10$。最终 GAN 损失 $\mathcal{L}_{gan}=\mathcal{L}_{G}+\mathcal{L}_{D}$（式 10）。

### 3.4 正则化

学出的 LUT 可能出现不光滑表面，相邻晶格的突变颜色会放大色差，在平滑区域产生条带（banding）伪影。为此引入两项正则：

**平滑正则**：受全变分（TV）启发，对 3D LUT 元素施加 $L_2$ 平滑：

$$
\mathcal{R}_{TV}=\sum_{c\in\{r,g,b\}}\sum_{i,j,k}\big(\|c^{O}_{(i+1,j,k)}-c^{O}_{(i,j,k)}\|^2+\|c^{O}_{(i,j+1,k)}-c^{O}_{(i,j,k)}\|^2+\|c^{O}_{(i,j,k+1)}-c^{O}_{(i,j,k)}\|^2\big),
\tag{11}
$$

再对 CNN 预测的权重加 $L_2$ 约束，得到总平滑项 $\mathcal{R}_{s}=\mathcal{R}_{TV}+\sum_n\|w_n\|^2$（式 12）。

**单调性正则**：保证输出随输入索引单调增加，既保持相对亮度/饱和度，也有助于更新未被训练数据覆盖的晶格参数，提升泛化：

$$
\mathcal{R}_{m}=\sum_{c\in\{r,g,b\}}\sum_{i,j,k}\big[g(c^{O}_{(i,j,k)}-c^{O}_{(i+1,j,k)})+g(c^{O}_{(i,j,k)}-c^{O}_{(i,j+1,k)})+g(c^{O}_{(i,j,k)}-c^{O}_{(i,j,k+1)})\big],
\tag{13}
$$

其中 $g(a)=\max(0,a)$ 为 ReLU。

最终损失：

$$
\mathcal{L}_{paired}=\mathcal{L}_{mse}+\lambda_s\mathcal{R}_s+\lambda_m\mathcal{R}_m,
\tag{14}
$$

$$
\mathcal{L}_{unpaired}=\mathcal{L}_{gan}+\lambda_s\mathcal{R}_s+\lambda_m\mathcal{R}_m,
\tag{15}
$$

经验设置 $\lambda_s=0.0001,\ \lambda_m=10$。

### 3.5 实现细节

基于 PyTorch，三线性插值用 CUDA 并行实现；Adam 优化；batch size=1；成对/非成对学习率分别为 $1e^{-4}$ 与 $2e^{-4}$；训练时随机裁剪 [0.6,1.0] 尺度、水平翻转、微调亮度与饱和度做数据增强。$N$ 个 LUT 中第一个初始化为恒等映射，其余为零映射；FC 层偏置初始化为 1，使初始输出接近输入，加快收敛。

## 4 实验

实验在两个数据集上进行：MIT-Adobe FiveK（5000 张 raw 照片，每张由 5 位专家润饰，采用专家 C 结果作 GT）与 HDR+（3640 个场景，用于学习相机成像管线中的 HDR 增强模块）。分别在 480p 与原分辨率（约 12–13 MP）下评估，指标为 PSNR、SSIM 与 CIELAB 色差 $\Delta E^*$（越小越好）。

消融实验表明：仅用 1 个 LUT 而无 CNN 时 PSNR 为 20.37 dB；加入 CNN 后 1 个 LUT 提升到 23.15 dB；$N=3$ 时达 25.21 dB、SSIM 0.922、$\Delta E^*=7.61$，而 $N=4,5$ 提升很小，故默认 $N=3$。速度方面，模型在 Titan RTX 上处理 4K 图像不到 2 ms，参数量不到 600K，比以往方法快两个数量级以上。

![图 6：模型对三幅不同图像生成的（融合后）图像自适应 LUT 的可视化。](figures/01_ImageAdaptive3DLUT_Zeng2020/ar5iv/web_008.png)

![图 7：FiveK 数据集上不同成对学习方法的照片润饰定性对比。](figures/01_ImageAdaptive3DLUT_Zeng2020/ar5iv/web_009.png)

![图 10：FiveK 与 HDR+ 上成像管线增强的成对学习方法定性对比。](figures/01_ImageAdaptive3DLUT_Zeng2020/ar5iv/web_012.png)

![图 12：对高动态范围场景的增强结果，模型有效增强了暗区。](figures/01_ImageAdaptive3DLUT_Zeng2020/ar5iv/web_014.png)

## 5 结论

本文提出首个数据驱动的图像自适应 3D LUT 学习框架：通过联合学习少量基础 LUT 与一个轻量 CNN 权重预测器，把多个 LUT 先融合再用一次三线性插值，实现了高质量、实时（4K < 2 ms）、低参数量（< 600K）的照片增强，并在两个基准上大幅超越 SOTA。局限在于 3D LUT 是全局变换，无法适应图像内部的局部区域，这在极端动态范围等场景中会影响局部增强质量。

> 原始论文 PDF：`01_ImageAdaptive3DLUT_Zeng2020.pdf`；完整英文底稿：`01_ImageAdaptive3DLUT_Zeng2020_latex.md`。
