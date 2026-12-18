# 模块化辐射传输（Modular Radiance Transfer, MRT）

> 原论文：*Modular Radiance Transfer*，Bradford J. Loos（Disney Interactive Studios / 犹他大学）、Lakulish Antani（UNC Chapel Hill）、Kenny Mitchell（Disney Interactive）、Derek Nowrouzezahrai、Wojciech Jarosz（Disney Research Zurich）、Peter-Pike Sloan（Disney Interactive）
> 出处：ACM Transactions on Graphics 30(6), Article 178, SIGGRAPH Asia 2011，10 页，DOI 10.1145/2024156.2024212
> 说明：中文翻译精读版。原文含数学公式，全部以 LaTeX 转写并逐条核对；原 PDF 10 页已逐页渲染到 `figures_mrt/`（`page_01.png` … `page_10.png`）。这篇正是"用简单代理几何（类似电影 bounce card）代替真实 Mesh、并用到 PCA/SVD 主成分分析做 GI"的工作。

## 摘要与核心思想

许多渲染算法愿意牺牲精度，换取高性能下看似合理的着色。MRT 对场景几何中的**粗尺度、远距离间接光照效果**建模，可从高端 GPU 扩展到低端移动平台。MRT 通过在简单形状上存储紧凑的传输算子，消除了与场景相关的预计算，这些形状类似电影制作中使用的反光板（bounce cards）。这些形状的模块化传输可以在运行时被实例化、扭曲（warped）和连接，从而在大型场景中得到近似的全局光传输。作者引入了对入射光照分布的先验（lighting prior），并在**低维子空间**中完成所有计算。由低秩近似导出的隐式光照环境又被用于建模次级效应，如体积传输变化、高阶辐照度以及通过光场（lightfield）的传输。MRT 是一种新的预计算光照方法，用新颖的低维子空间光传输模拟，在高可用性与便携性、低内存占用、快速制作迭代之间取得平衡。

![图 1：19 个方块组成的洞穴场景、4 个光源，在约化子空间中计算的间接光。作者在简单代理形状上推导低维传输算子，运行时对其扭曲组合，高端 GPU 上超过 475 FPS，移动平台超过 45 FPS。](figures_mrt/page_01.png)

## 1 引言

间接照明提升真实感。环境光项（ambient）是廉价近似但不响应动态光照；精确实时技术难以扩展到复杂场景；PRT 变体产生柔和光照但通常假设静态场景与光照，预计算迭代慢、内存需求大。MRT 针对场景几何中的粗尺度、远距离间接光，能对动态光照给出合理平滑的响应，性能极高，并支持快速美术迭代。

作者的形状受电影实景拍摄中的反光板启发：这些平面只近似真实几何的间接光，但提供高度可控性来得到期望光照。MRT 的流程：为少数几个规范的简单"形状"预计算光传输算子（LTO），然后交互式地把这些形状及其 LTO 扭曲、组合到更复杂的几何上。这些**形状代理**用于建模 direct-to-indirect 传输，再作为光照图应用到真实场景几何。代理之间的间接光流动用光场建模，所有计算都在极低维子空间中完成。

MRT 的贡献：

- 用新颖光照先验得到紧凑传输算子：在专门的 light prior 基中表示直接光与间接光，构建紧凑高效的 LTO 来传播多次间接光反弹
- 模块化、与场景无关的传输计算：不同规范形状的 LTO 经扭曲与组合，实现复杂场景几何到简单形状及其 LTO 的即时映射
- 灵活高效的实现：从低端移动平台到高端 GPU 都能高性能运行

## 2 相关工作

交互式全局光照：instant radiosity 注入虚拟点光源（VPL）、屏幕空间辐射度、多分辨率高度场采样、实时光线追踪等，都难以扩展到大场景或不适合严格的游戏渲染预算。LPV（Light Propagation Volumes）用体积网格传播 SH 辐射分布，避免预计算，但低端平台难以实现，且辐射传播的能量损失妨碍远距离传播。

预计算光传输：PRT 对基光照计算着色响应；MRT 建立在 direct-to-indirect transfer 之上，但用针对合理直接/间接光照定制的基来表示传输，在小的形状字典上快速预计算。

近似技术：SSAO 用深度缓冲采样近似 AO，无法建模画面外的光照；MRT 针对粗、柔和、往往远距离的间接光。

**表面法线与体积光变化：** Meyer 和 Anderson 对含噪间接光做 PCA，利用颜色渗透的低频特性快速滤除噪声；受此启发，MRT 为物理可实现的直接光与间接传输预计算基，并耦合这些空间以高效计算。Ashdown 也对传输算子做频谱分析，但 MRT 使用直接光分布先验、为直接/间接光构造低维基，并在约化空间中完成全部传输。

## 3 预备知识与标准 direct-to-indirect 传输

符号约定：斜体表示标量与 3D 点/向量（如 $\omega$），粗体小写表示列向量（如 $\mathbf{l}$），粗体大写表示矩阵（如 $\mathbf{T}$）。

在场景中选择 $n$ 个表面位置采样直接光，direct-to-indirect 传输把直接光照映射到这些点的间接光照：

$$
\mathbf{l}_{ind} = \mathbf{F}\,\mathbf{l}_{d},
\tag{1}
$$

其中 $\mathbf{l}_d$、$\mathbf{l}_{ind}$ 是 $n$ 维直接/间接辐照度向量，$\mathbf{F}$ 是单次反弹传输算子。$\mathbf{F}$ 随 $O(n^{2})$ 增长，限制了运行时性能。可用 SVD 近似：$\mathbf{F}=\mathbf{U}_f \boldsymbol{\Sigma}_f \mathbf{V}_f^{T}$，保留前 $k$ 个最大奇异值得到 $\mathbf{l}_{ind}\approx\tilde{\mathbf{U}}_f\tilde{\boldsymbol{\Sigma}}_f\tilde{\mathbf{V}}_f^{T}\mathbf{l}_d$。但表 2 显示，为达到 80%/90%/95% 能量需保留 164/240/313 个奇异值（对 $n=6\times16^{2}$ 的立方体），$k$ 太大，因此改用下面的光照先验方法。

## 4 约化的 direct-to-indirect 传输

对 $\mathbf{F}$ 做 SVD 假设任意 $n$ 维直接光模式均匀分布，解释了奇异值衰减慢的原因。真实场景中直接光服从（简化的）渲染方程，并非任意分布。作者定义一个关于直接光分布的光照先验，构造由物理合理的 $\mathbf{l}_d$ 张成的空间，其维数远小于 $n$。

先在规范块形状内均匀放置球光源、计算直接光，得到样本 $\{\mathbf{l}_{d0},\dots,\mathbf{l}_{dm}\}$，作为列构成矩阵 $\mathbf{L}_d$，做 SVD：$\mathbf{L}_d=\mathbf{U}_d\boldsymbol{\Sigma}_d\mathbf{V}_d^{T}$，**左奇异向量给出光照先验基 $\mathbf{P}=\tilde{\mathbf{U}}_d$**。表 2 显示 $\mathbf{L}_d$ 的奇异值快速衰减，说明物理可实现的直接光位于低维线性子空间 $\dim(\mathbf{L}_d)\ll n$。作者**不减均值、不做标准 PCA**，因为要表示任意强度的光照，所有尺度的输入模式都应被良好表示。

### 4.1 间接光空间中的光传输

任何合理间接光可近似为间接光的线性组合：$\mathbf{l}_{ind}=\mathbf{F}\mathbf{P}[\mathbf{P}^{T}\mathbf{l}_d]$。为提高效率，右乘缩放矩阵 $\mathbf{S}=\tilde{\boldsymbol{\Sigma}}_d$：

$$
\mathbf{l}_{ind} = \mathbf{F}\,\mathbf{P}\,\mathbf{S}\,\mathbf{S}^{-1}\mathbf{P}^{T}\mathbf{l}_d,
\tag{2}
$$

定义光空间间接 LTO $\mathbf{M}=\mathbf{F}\mathbf{P}\mathbf{S}$（把缩放后的直接光先验系数映射到间接光），对其做 SVD：$\mathbf{M}=\mathbf{U}_m\boldsymbol{\Sigma}_m\mathbf{V}_m^{T}$。$\mathbf{M}$ 的奇异值衰减比 $\mathbf{F}$、$\mathbf{L}_d$ 都快得多，保留 $k_b\ll n$ 个奇异值：

$$
\mathbf{l}_{ind}\approx\mathbf{U}_b\,\mathbf{T}_{d\to b}\,\mathbf{l}_d=\mathbf{U}_b\,\mathbf{b},
\tag{3}
$$

其中 $\mathbf{T}_{d\to b}=\tilde{\mathbf{V}}_m^{T}\mathbf{S}^{-1}\mathbf{P}^{T}$ 把 $\mathbf{l}_d$ 映射为谱系数 $\mathbf{b}$，$\mathbf{U}_b=\tilde{\mathbf{U}}_m\tilde{\boldsymbol{\Sigma}}_m$ 的列构成间接光空间基。表 2 中 $\mathbf{M}$ 仅 1/5/8 个奇异值即可捕获 80%/90%/95% 能量。

**隐式光照环境（implicit lighting environment）：** 是否存在直接光模式 $\mathbf{L}_{imp}$ 使 $\mathbf{U}_b=\mathbf{F}\mathbf{L}_{imp}$？由 $\mathbf{M}=\mathbf{F}\mathbf{P}\mathbf{S}=\mathbf{U}_m\boldsymbol{\Sigma}_m\mathbf{V}_m^{T}$，右乘 $\mathbf{V}_m$ 得 $\mathbf{U}_m\boldsymbol{\Sigma}_m=\mathbf{F}\mathbf{P}\mathbf{S}\mathbf{V}_m$，而左边即 $\mathbf{U}_b$，故：

$$
\mathbf{L}_{imp}=\mathbf{P}\,\mathbf{S}\,\mathbf{V}_m.
$$

它用于生成表面高阶光照变化、场景中的体积采样、连接形状间的接口光场。

![图 2：MRT 概览。字典创建为场景无关形状预计算光照先验与基；关卡创建映射形状并生成光场传播矩阵；运行时生成 b、r 向量，用基计算间接光。](figures_mrt/page_04.png)

## 5 形状之间的 direct-to-indirect 传输

**接口：远场光传输耦合。** 方法不依赖字典内容，作者展示了立方体与圆柱字典。对立方体形状创建五个算子：$\mathbf{R}_{b\to rlf}$ 描述光如何从每个形状经缺失面/接口离开，$\mathbf{R}_{\nwarrow,\uparrow,\nearrow}$ 描述接口间传输，$\mathbf{T}_{rlf\to r}$ 描述从接口到块表面的传输。五个算子根据块布局在关卡创建时串接，生成稀疏块矩阵 $\mathbf{T}_{b\to r}$，描述每个块发出的光如何照亮所有相连块。

构造原始光场矩阵 $\mathbf{H}_{lf}$，对其做 SVD $\mathbf{H}_{lf}\approx\tilde{\mathbf{U}}_{rlf}\tilde{\boldsymbol{\Sigma}}_{rlf}\tilde{\mathbf{V}}_{rlf}^{T}$，保留 $k_{rlf}$ 个左奇异向量并乘以奇异值 $\mathbf{H}_{rlf}=\tilde{\mathbf{U}}_{rlf}\tilde{\boldsymbol{\Sigma}}_{rlf}$，形成低秩约化光场基。类似地计算 $\mathbf{G}=\mathbf{F}_{rlf}\mathbf{H}_{rlf}$ 的 SVD，保留左奇异向量形成间接光场基 $\mathbf{U}_r$，$\mathbf{T}_{rlf\to r}=\tilde{\boldsymbol{\Sigma}}_g\tilde{\mathbf{V}}_g^{T}$ 把约化光场系数映射到响应 $\mathbf{r}$。**只保留在约化空间中作用的算子，光场从不需要重建，节省大量内存与计算。**

## 6 真实场景上的 direct-to-indirect 传输

将形状内部与外部的简单形状传输算子组合，快速近似任意场景的 direct-to-indirect 传输。每帧计算平滑、合理、动态的间接光。

**2D 形状字典：** 考虑立方体沿缺失面相连的 2D 迷宫，字典包含 0 到 4 个面缺失的所有立方体，利用对称性共 6 个条目。（2D 迷宫中所有立方体保留顶/底面；3D 迷宫无此约束，字典 9 个元素。）

**制作场景代理（scene proxy）：** 把复杂几何映射到字典中的少数相连块。用极其粗糙的代理几何捕捉大尺度间接光，类似电影中的反光板。真实场景必须先映射到字典形状：代理中每个形状是字典元素的实例变换，并含光照图图集中的一块纹理区域。可在运行时对形状施加严重扭曲来减少伪影。

**接口的远距离光传输传播：** 生成代理形状后，计算块稀疏算子 $\mathbf{T}_{b\to r}$，把各形状的 b 系数映射到各接口的 r 系数。用块连通性的广度优先遍历（最大深度 $d_{max}$）构建 $\mathbf{T}_{b\to r}$ 的列：从源块 x 出发，每遍历一个接口就左乘 $\{\mathbf{R}_{\nwarrow},\mathbf{R}_{\uparrow},\mathbf{R}_{\nearrow}\}$ 之一，最后左乘 $\mathbf{T}_{rlf\to r}$ 存储。该过程只在场景创建时执行，示例中都不到一秒。

![图 3：左，从含红色接口的块发出的光传播到迷宫中所有可见外出接口；右，所有对红色接口贡献光的块，即 $\mathbf{T}_{b\to r}$ 的行与列。](figures_mrt/page_05.png)

**间接光空间中的高阶辐照度：** 用向量值辐照度替代标量间接辐照度（式 3 中 $\mathbf{U}_b$ 的列），以建模高频法线贴图表面细节。为每个规范块在 $n$ 个采样点推导最优半球线性 SH（OHLSH）基，得到 $\mathbf{U}_{\vec{b}}$：用 $\mathbf{L}_{imp}$ 照亮块，把辐照度分布投影到二次 SH，再解析映射到 4D OHLSH 向量。

**参数化辐照度体积：** 为动态几何（角色、柱子和雕像等"装饰杂物"）计算场景中均匀采样的三阶 SH 光探针（lightprobe），用算子 $\mathbf{U}_{b}^{vol}$（$9\times k_{self}$）从隐式光收集辐射。

![图 4：法线贴图迷宫（上）与 Great Hall（下）中用向量辐照度表现表面细节。](figures_mrt/page_06.png)

## 7 实现

### 7.1 预计算

大多数示例块每面 162 个采样点。通过光线追踪缩放后的先验向量（$\mathbf{P}$ 的列）并用 16K gather 光线做重要性采样来计算 $\mathbf{M}$，由此得到 $\mathbf{U}_b$、$\mathbf{L}_{imp}$、$\mathbf{T}_{d\to b}$。圆柱字典每形状 642 个采样点。为 iPad 和 x86 CPU 还计算了只含标量表面响应的低分辨率字典（少于 62 个采样会产生明显伪影）。预计算字典（不含接口）需 4.7MB、59 秒构建、60 秒富集；接口增加 260 秒与 1.2MB 内存。

### 7.2 把形状映射到复杂场景

两种方式：游戏场景中美术用关卡编辑器映射块；极端压力下用单个块建模 Great Hall，通过立方体相机渲染降采样"几何纹理"对顶点分类，再正交投影计算纹理坐标。

### 7.3 简单的运行时实现

1. 在每个块中以约化分辨率计算直接光 $\mathbf{l}_d$；2. 计算每块谱系数 $\mathbf{b}=\mathbf{T}_{d\to b}\mathbf{l}_d$；3. 在光照图中计算块内间接光 $\mathbf{U}_b\mathbf{b}$；4. 计算接口响应系数 $\mathbf{r}=\mathbf{T}_{b\to r}\mathbf{b}$；5. 把外部块响应 $\mathbf{U}_r\mathbf{r}$ 混合进光照图；6. 创建带填充的光照图纹理消除接缝；7. 用动态间接光光照图渲染场景；8.（可选）从 b、r 计算间接光体积；9.（可选）用体积光照渲染动态物体。与 Enlighten 类似，把间接光（乘反照率）反馈回直接光缓冲即可得到多次反弹，开销很小。

![图 8：把上一次迭代的间接光缓冲反馈回直接光缓冲，产生多次反弹。](figures_mrt/page_07.png)

### 7.4 结果

GPU 性能在 NVIDIA 480 GTX + DX11 上测得；直接光的全向阴影图渲染是主要瓶颈。间接光性能随块数线性增长，最贵阶段是计算 b。iPad 大迷宫 12.9ms、x86 6.2ms、GPU 1.0ms。

![图 10：多个随机迷宫的平均性能（随块数变化）。](figures_mrt/page_07.png)

## 8 讨论

MRT 目标是响应动态直接光的大尺度间接光，能应用于精细表面细节并支持动画角色，介于简单环境项与精确昂贵模拟之间。用单个盒映射场景时，只用第一模式相当于由场景直接光平均得到的"智能环境项"，高阶模式增加空间变化；即使极端情况下也"优雅退化"，给出平滑合理结果。局限：所有计算在约化空间中进行，无法捕捉先验之外的光照条件；阴影、强反照率变化和游戏中的直接光常在先验之外，可用富集（enrichment）得到合理结果。作者选择简单先验，以精度换取灵活性和性能。

**非漫反射传输：** 标量（漫反射）响应可替换为带方向的辐射表示（如 SH 或小波基），传输算子可扩展支持非漫反射，但高频光泽传输仍是未来工作。

**间接阴影：** 建模粗尺度间接阴影（如迷宫角落），忽略块内大尺度间接阴影；加入直接光后通常难以察觉。

**字典形状：** 限制为基本形状可消除与场景相关的传输预计算，但牺牲了通用性；通过传输耦合、扭曲、体积采样和法线变化支持得到缓解。

## 9 结论与未来工作

MRT 针对合理、大尺度、柔和的间接光，用场景无关的传输扭曲与耦合，通过作用于简单形状的约化维算子（再扭曲耦合到复杂场景）实现极高性能。体积与向量值扩展支持高频表面细节与动态物体。未来工作包括支持带"洞"的块（门窗）、半自动与美术指导的映射控制。

## 致谢

作者感谢 Marek Romanowski 的富有成果的讨论，以及 Ladislav Kavan、Peter Shirley 的反馈，Stephen Duck 与 MIT 图形组的帮助。

---

关于你记忆中的"凸包"：MRT 的代理形状是立方体/圆柱（bounce cards 式），并非严格凸包；它确实用 SVD/PCA 类低秩方法在约化子空间做 GI。严格意义的凸包代理 + 光线追踪 GI 更接近 2022 年《战神：诸神黄昏》GDC 分享里的代理几何做法，与本篇是不同工作。

> 原始论文：`Modular_Radiance_Transfer_2011.pdf`（同目录，来源 UCSD 镜像）；原页渲染图 `figures_mrt/`。
