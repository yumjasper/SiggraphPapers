# NLUT：基于神经网络的 3D 查找表用于视频写实风格迁移

> 原论文：*NLUT: Neural-based 3D Lookup Tables for Video Photorealistic Style Transfer*
> 作者：Yaosen Chen, Han Yang, Yuexin Yang, Yuegen Liu, Wei Wang, Xuming Wen, Chaoping Xie
> 发表：arXiv:2303.09170 (2023)
> 说明：本文为中文精读版，公式保留原始 LaTeX，插图为原论文图片（本地提取）。

## 摘要

视频写实风格迁移旨在让视频具有与风格图像相似的写实风格，同时保持时间一致性。现有方法逐帧做写实风格迁移，效率低且无法保证时间一致性。本文使用**基于神经网络的 3D 查找表（LUT）**进行写实风格迁移，在效率与效果间取得平衡：先在大规模数据集上训练一个生成写实风格 3D LUT 的神经网络；针对特定视频做迁移时，选取关键帧与风格图像作为数据源对网络做微调（test-time training）；最后用微调后网络生成的 3D LUT 查询视频颜色，实现超快速迁移，处理 8K 视频每帧不到 2 ms。实验表明该方法不仅支持任意风格图像的写实迁移，在视觉质量与一致性上也优于现有方法。

## 1 引言

写实风格迁移要求内容结构不变而色彩风格写实化。已有图像方法（如 AdaIN、PCA、DTP）逐帧处理视频会带来时间不一致与高额计算开销。本文的关键洞察是：3D LUT 只做颜色映射，天然逐像素一致，非常适合视频；用神经网络**生成** 3D LUT 可支持任意风格，同时保持极高推理效率。

## 2 相关工作

（涵盖图像/视频风格迁移、LUT 压缩表示 CLUT 等，此处从略。）

## 3 方法

整体流程：先在大数据集训练神经 LUT 网络生成风格化 3D LUT；再对特定内容与风格图像做测试时训练，得到特定风格 3D LUT；最后用该 LUT 对视频做迁移。

### 3.1 用于图像处理的 LUT

3D LUT 通常表示为三维数组 $\bm{\phi}\in\mathbb{R}^{3\times D_x\times D_y\times D_z}$（通常 $D_x=D_y=D_z=D$），可拆为三个子表 $\bm{\phi}^c\ (c\in\{r,g,b\})$。它把 RGB 空间每维离散为 $D$ 个 bin，共 $D^3$ 个离散颜色 $\{(i,j,k)\}$，存储各自映射色 $(\bm{\phi}^r_{[i,j,k]},\bm{\phi}^g_{[i,j,k]},\bm{\phi}^b_{[i,j,k]})$。以 $I$ 为输入、$O$ 为输出，颜色变换为：

$$
O=\bm{\phi}(I).
\tag{1}
$$

CLUT 用线性空间变换把 $\bm{\phi}^c$ 压缩为 $\bm{\psi}^c$：把 $D_x$ 降到 $S$、$D_y\times D_z$ 降到 $W$，变换矩阵 $\bm{M}=\{\bm{M}_s\in\mathbb{R}^{D\times S},\bm{M}_w\in\mathbb{R}^{W\times D^2}\}$，默认 $S=W=32$。从 CLUT 重建 3D LUT：

$$
\bm{\phi}=f(\bm{\psi},\bm{M})=h([\bm{M}_s\bm{\psi}^r\bm{M}_w,\ \bm{M}_s\bm{\psi}^g\bm{M}_w,\ \bm{M}_s\bm{\psi}^b\bm{M}_w]),
\tag{2}
$$

其中 $h$ 为从 $\mathbb{R}^{3\times D\times D^2}$ 到 $\mathbb{R}^{3\times D\times D\times D}$ 的重塑操作。于是式 (1) 可写为：

$$
O=\bm{\phi}(I)=f(\bm{\psi},\bm{M})(I).
\tag{3}
$$

### 3.2 神经 LUT 网络

网络输入风格图像与内容图像，输出对应 3D LUT。先把全尺寸图像下采样以节省显存，再用预训练 VGG 抽取多尺度风格特征 $\{F^s_j\}_{1\le j\le4}$ 与内容特征 $\{F^c_j\}$；对各尺度特征做卷积，用 **AdaIN** 融合，再经自适应平均池化得到同维特征，拼接后输入分类器预测 N 个基础 CLUT 的线性组合权重。最终 CLUT 用 N 个基础 CLUT 的线性组合表示：

$$
\bm{\psi}=\sum_{n=1}^{N} w_i\,\bm{\psi}_i,
\tag{4}
$$

其中 $\bm{\psi}_i$ 为基础 CLUT，$w_i$ 为其线性组合权重（参数随网络训练学习）。因此神经 LUT 网络可表示为：

$$
\bm{W}=\{w_i\}_{1\le i\le N}=f_{NLUT}(I^s_f,I^c_f).
\tag{5}
$$

推理时由风格图 $I^s_f$ 与内容图 $I^c_f$ 得到风格化 CLUT $\bm{\psi}_{sed}$：

$$
I_{sed}=\bm{\phi}_{sed}(I^c_f)=f(\bm{\psi}_{sed},\bm{M})(I^c_f).
\tag{6}
$$

### 3.3 损失函数

类似 AdaIN，用预训练 VGG 抽取内容、风格、风格化图像的特征。风格损失（匹配各层特征均值与方差）：

$$
L_s=\sum_{i=1}^{4}\|\mu(F^i_s)-\mu(F^i_{sed})\|_2+\|\sigma(F^i_s)-\sigma(F^i_{sed})\|_2,
\tag{7}
$$

内容损失只用最后一层特征：

$$
L_c=\|(F^4_s)-(F^4_{sed})\|_2.
\tag{8}
$$

为保证生成的 3D LUT 色彩映射平滑，沿用已有工作的平滑 $R_s$ 与单调 $R_m$ 正则，总损失：

$$
L=\lambda_s L_s+\lambda_c L_c+\lambda^r_s R_s+\lambda^r_m R_m.
\tag{9}
$$

### 3.4 训练策略

第一阶段：在 MS-COCO 上以随机采样的风格图与内容图训练神经 LUT 网络与基础 CLUT（约束风格与内容损失）；第二阶段：从特定视频抽取关键帧作内容图，用指定风格图做微调（test-time training），生成该视频的专属风格 3D LUT；最后用该 LUT 对视频逐像素查表插值得到风格化视频。训练用 Adam（batch 6，350k 次迭代），微调约 20 次迭代（30 秒内），学习率 $1e^{-4}$，单块 TITAN RTX。

![图 4：与写实风格视频方法的定性对比（8 段来自 pixabay/pexels 的视频）。](figures/04_NLUT_Chen2023/ar5iv/web_001.png)

## 4 实验

在 8 段视频上用 warped LPIPS 衡量短程（间隔 5 帧）与长程（间隔 35 帧）时间一致性：

$$
E(O_i,O_j)=LPIPS(O_i,M_{i,j},W_{i,j}(O_j)),
\tag{10}
$$

其中 $W$ 为 warp 函数、$M$ 为 warp mask，仅统计 mask 内像素。NLUT 在短程/长程一致性上均显著优于 AdaIN、MCCNet、ReReVST、PCA 等方法。定性结果显示：NLUT 在保持内容细节（如远处建筑纹理）的同时实现写实风格化，且视觉质量优于其他方法。效率上，8K 视频每帧不到 2 ms，远超逐帧方法。

## 5 结论

NLUT 用神经网络生成用于写实风格迁移的 3D LUT，结合大数据预训练与视频特定的测试时微调，实现了任意风格的写实视频风格迁移，兼具优异的时间一致性、视觉质量与极高效率（8K < 2 ms/帧）。

> 原始论文 PDF：`04_NLUT_Chen2023.pdf`；完整英文底稿：`04_NLUT_Chen2023_latex.md`。
