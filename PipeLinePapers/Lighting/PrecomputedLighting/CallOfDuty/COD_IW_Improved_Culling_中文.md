# 使命召唤：无限战争中的改进型 Tiled 与 Clustered 渲染剔除

> 原演讲：*Improved Culling for Tiled and Clustered Rendering in Call of Duty: Infinite Warfare*
> 作者：Michal Drobot（Principal Rendering Engineer, Infinity Ward / Activision）
> 出处：SIGGRAPH 2017，Advances in Real-Time Rendering 课程，2017 年 7 月 30 日 – 8 月 3 日，洛杉矶
> 官方 PDF：`COD_IW_Improved_Culling_SIGGRAPH2017.pdf`（同目录）
> 说明：本文为幻灯片中文翻译精读版。原演讲以要点、代码片段与示意图为主，几乎无传统数学公式（关键 LUT 公式已在文中转写为 LaTeX）。全套 82 页原页渲染图存放于 `figures_cod/`，文件名 `page_01.png` … `page_82.png`；文中按章节插入代表性页面图。

## 演讲概述

本演讲介绍《使命召唤：无限战争》（COD:IW）中使用的两项新型渲染算法：

- **Z-Binning**：相比经典 tiled 与 clustered 技术，显著提升体素化（volumetric）实体与几何体之间剔除的质量与性能。
- **Conservative Proxy Culling（保守代理剔除）**：使用定制的保守光栅化方法进一步提升剔除质量，大幅改善复杂遮挡场景。

演讲面向具备 tiled/clustered 渲染经验、并了解 GCN 硬件基础知识的渲染工程师，涵盖设计过程、最终管线，以及两种算法在 AMD GCN GPU 上的深入实现。

![图：演讲封面（p1）](figures_cod/page_01.png)

## 1 Plus(+) 方法介绍

"Plus(+) 方法"指 Forward+/Deferred+ 这类基于空间加速结构的渲染方式，其算法步骤为：

- 维护一个渲染实体（rendering entities）列表
- 构建一个空间加速结构，其中每个单元存放剔除后的实体列表
- 每个采样点执行算法：遍历加速结构、迭代遍历现存实体
- 也称为 Tiled / Clustered Forward+ / Deferred+

![图：Plus(+) 方法算法步骤（p4）](figures_cod/page_04.png)

## 2 空间加速结构：Frustum（视锥）

**Tile（块）方式：**

- 需要深度预通道（depth pre-pass）
- 针对 tile 边界与深度最小/最大值剔除实体
- 2D 密集网格，例如 8×8 像素的 tile
- 缺点：受深度不连续（depth discontinuities）影响严重

![图：Tile 空间加速结构示意（p5）](figures_cod/page_05.png)

**Cluster（簇）方式：**

- 不需要深度预通道，直接针对 3D cluster 剔除实体
- 允许视锥内任意 3D 查找
- 深度不连续问题可在内存允许范围内缓解
- 采用 Z-slice（深度切片）分布
- 由于内存限制，在 2D 上可能较稀疏

![图：Cluster 空间加速结构示意（p6）](figures_cod/page_06.png)

## 3 数据结构与发散（Divergence）性能问题

不同数据结构在 GPU wavefront 执行时会遇到不同程度的发散问题：

- **Tile**：Forward 中一个三角形可能跨越多个 tile；Deferred 中 wavefront 可与 tile 大小对齐
- **Cluster**：Forward 中三角形可能跨越多个 cluster；Deferred 中 wavefront 可能跨越多个 Z-slice
- **Voxel Tree**：wavefront 可能跨越多个 voxel
- **Triangle / Texel**：wavefront 可能跨越多个三角形/纹素

发散带来的性能代价：

- 高 VMEM（向量内存）与 VALU（向量 ALU）开销
- 发散点之后的所有计算（如 tile 内）都按向量（per vector）进行
- 所有内存加载即使是连贯的，也会按向量发生，从而冲击 TCC 单元
- 内存地址运算按向量进行，进一步增加 VALU 成本
- 高 VGPR 开销：因为所有操作都基于向量，常量数据（如实体描述符）也必须加载进 VGPR

![图：数据结构与打包 wavefront 示意（p7）](figures_cod/page_07.png)

## 4 数据容器与标量化的引出

从这一部分开始讨论"数据结构与标量化（Scalarization）"。

**标量化的核心思想：** 一次只在"一个发散项"上执行 wavefront，即遍历 wavefront 采样的所有项，把除当前选中项外的所有 lane 屏蔽掉，处理完再移动到下一项。这一方法既可用于 Forward 也可用于 Deferred。其效果是显著降低 VGPR 占用：原本每项需 20 个 VGPR、4 项并发共 80 VGPR，标量化后同一时刻只有一项活跃，总计仅 20 VGPR。

![图：向量化与标量化 VGPR 对比（p10）](figures_cod/page_10.png)

## 5 数据容器：层次化（Hierarchical）

层次化容器结构：

- 指向叶 cluster 的指针
- 叶 cluster 在每个条目中存储所有可见实体的指针
- 不受实体数量限制
- 但因间接寻址导致遍历昂贵，内存开销可变

遍历示意：从全局空间加速结构经 2D/3D 查找得到叶指针，叶负载（leaf payload）中存放实体索引（如 5、7），相同叶应合并。

**Baseline 层次容器迭代器（标量版前）：**

```cpp
// Typical Hierarchical Container iterator
address = containerAddressFromSamplePosition( samplePosition );
// Find address of container for 2D / 3D position
// First entry is the header. Read and advance pointer
header = g_EntityClusterData[address++];
entityCount = GetEntityCountFromHeader( header );
// Iterate over entities inside the container
for ( entityItr = 0; entityItr < entityCount; entityItr++ )
    ProcessEntity( g_EntityClusterData[address++] );
```

**按容器标量化的迭代器：**

```cpp
// Hierarchical Container iterator scalarized over containers
address = containerAddressFromSamplePosition( samplePosition );
uniformAddress = address;
currentLaneID = WaveGetLaneIndex();
execMask = ~ulong( 0 );   // init mask to 111...111 - open for all lanes
ulong currentLaneMask = ulong( ulong( 1 ) << ulong( currentLaneID ) );
while ( ( execMask & currentLaneMask ) != 0 )   // set EXEC to remaining lanes
{
    uniformAddress = WaveReadFirstLane( address );
    laneMask = WaveBallot( uniformAddress == address );
    execMask &= ~laneMask;   // remove currently alive lanes from mask
    if ( uniformAddress == address )   // execute for lanes with matching coherent address
    {
        header = g_EntityClusterData[uniformAddress++];
        entityCount = GetEntityCountFromHeader( header );
        for ( entityItr = 0; entityItr < entityCount; entityItr++ )
            ProcessEntity( g_EntityClusterData[uniformAddress++] );
    }
}
```

**层次容器标量化的特点：** Shader 完全标量化；VMEM/SMEM 与 VALU/SALU 平衡更好；VGPR 占用低（类似 Forward 的常量加载）；但性能变化大，若同一实体出现在不同容器中，wavefront 可能多次处理同一实体，依数据连贯性/冗余度甚至可能变慢。理想情况是"在实体级别标量化"，这需要有序容器：Flat Bit Arrays。

![图：层次化容器结构（p11）](figures_cod/page_11.png)

## 6 数据容器：Flat（扁平位数组）

**Flat Bit Array：**

- 一组位（bits），第 N 位代表全局列表中第 N 个实体的可见性
- 遍历简单：逐位迭代
- 受内存/实体数限制，主要用于 per-frustum 场景

结构：从 per-frustum 剔除后的 M 个实体列表，构建含 M 个位的空间加速结构，经 2D/3D 查找得到位掩码（如 `0 1 1 0`），据此对实体（如 5、7）执行处理。

**Baseline Flat Bit Array 迭代器（逐 lane）：**

```cpp
wordMin = 0; wordMax = max( MAX_WORDS - 1, 0 );
address = containerAddressFromSamplePosition( samplePosition );
// Read range of words of visibility bits
for ( uint wordIndex = wordMin; wordIndex <= wordMax; wordIndex++ )
{
    // Load bit mask data per lane
    mask = entityMasksTile[address + wordIndex];
    while ( mask != 0 )   // processed per lane
    {
        bitIndex = firstbitlow( mask );
        entityIndex = 32 * wordIndex + bitIndex;
        mask ^= ( 1 << bitIndex );
        ProcessEntity( entityIndex );
    }
}
```

**按实体标量化的迭代器：** 用 `WaveAllBitOr` 把所有 lane 的位掩码合并为一个统一掩码，全 wavefront 只对合并后的位掩码标量处理一次：

```cpp
// Compact word bitmask over all lanes in wavefront
mergedMask = WaveReadFirstLane( WaveAllBitOr( mask ) );
while ( mergedMask != 0 )   // processed scalar over merged bitmask
{
    bitIndex = firstbitlow( mergedMask );
    entityIndex = 32 * wordIndex + bitIndex;
    mergedMask ^= ( 1 << bitIndex );
    ProcessEntity( entityIndex );
}
```

**Flat 容器标量化的效果：** 位掩码标量化后 shader 完全标量化、每个实体只执行一次；VGPR 占用低；效率显著高于 baseline；代码也更优雅。合成测试 shader 结果：

| 方案 | VGPR 数 | 占用率 | 开销 |
| --- | --- | --- | --- |
| Base F+ | 56 | 5 | 100% |
| Hierarchical F+ Scalarized | 32 | 8 | 98% |
| Flat F+ Scalarized | 32 | 8 | 72% |

**小结：** 层次容器可在容器级别标量化（Tile/Cluster/Voxel 地址）；Flat 容器可在所存实体级别标量化（Light/Probe/Decal 索引）。

![图：Flat Bit Array 结构（p15）](figures_cod/page_15.png)

## 7 Z-Binning

### 7.1 动机

开放世界（open world）的深度范围极大，在深度复杂度高时，clustering 的性能/内存难以满足高效率需求。需要在深度不连续、空间分辨率、内存开销与 Z 方向扩展之间权衡：Tile 在深度不连续上较差但内存友好；Cluster 深度不连续好但内存开销大。

### 7.2 概念

将光源按深度分桶（bin）。示意中实体 9、3、7、5、1、8 被分配到 Z-Bin 0/1/2，每个 bin 记录其内容（如 bin 2 含 9|5|8，bin 1 含 3|7，bin 0 含 1）。

![图：Z-Binning 概念（p27）](figures_cod/page_27.png)

### 7.3 高效 LUT

为每个 Z-bin 建立一个查找表，记录该 bin 内的最小/最大光源 ID：

$$
\text{ZBIN}\big[\operatorname{int}(\text{LinearZ} / \text{BIN\_WIDTH})\big] = \text{MIN\_LIGHT\_ID\_IN\_BIN} \;|\; \text{MAX\_LIGHT\_ID\_IN\_BIN}
$$

即 `ZBIN[int(LinearZ/BIN_WIDTH)] = MIN_LIGHT_ID | MAX_LIGHT_ID`。表中每条索引 `Idx` 对应数据 `Data`（min|max），如 `5 → 3|5`、`4 → 1|2` 等。

![图：Z-Binning 高效 LUT（p29）](figures_cod/page_29.png)

### 7.4 F+ 渲染器中的 Z-binning 算法

**CPU 端：** 按 Z 对光源排序；在整个可能深度范围上设置均匀分布的 bin；生成 2×16bit 的 LUT，记录每个 bin 边界内的最小/最大光源 ID。

**GPU 端（PS/CS）：** 向量加载 ZBIN；得到 wave 统一（wave uniform）的 LIGHT MIN/MAX ID；从 MIN/MAX 范围做 wave 统一的 light bit WORDS 加载；由 LIGHT MIN/MAX ID 生成向量位掩码；用向量 Z-Bin 掩码对统一光源做屏蔽。

**带 Z-Bin 屏蔽字（word）的 Flat Bit Array 迭代器（片段）：**

```cpp
zbinData = maskZBin.TypedLoad( zbinAddr, TYPEMASK_NUM_DATA( FORMAT_NUMERICAL_UINT, FORMAT_DATA_16_16 ) );
minIdx = zbinData.x;  maxIdx = zbinData.y;
mergedMin = WaveReadFirstLane( WaveAllMin( minIdx ) );  // scalar from this point
mergedMax = WaveReadFirstLane( WaveAllMax( maxIdx ) );
wordMin = max( mergedLightMin / 32, wordMin );
wordMax = min( mergedLightMax / 32, wordMax );
```

再用 Z-Bin 掩码 `zbinMask = BitFieldMask( maskWidth, localMin )` 对每字的位掩码做 `mask &= zbinMask` 屏蔽。

![图：F+ 渲染器 Z-binning 算法（p30）](figures_cod/page_30.png)

### 7.5 Z-Binning 内存与性能

内存/复杂度对比（256 bit array）：

| 结构 | XY 分辨率 | Z 分辨率 | 复杂度 | 存储 | 每实体剔除操作数 |
| --- | --- | --- | --- | --- | --- |
| Tiled Buffer | 240×135 | 1 | O(X·Y) | 1,036 KB | 32,400 |
| Tiled + ZBin | 240×135 | 8096 | O(X·Y+Z) | 1,036 KB + 32 KB | 32,400 + 8,096（简单） |
| Clustered | 60×32 | 18 | O(X·Y·Z) | 1,106 KB | 34,560 |

性能（PS4 1080p）：

- **机库火焰场景（Hangar Fire Scene）**：Tiled Buffer 9.00 ms；Tiled + Zbin 7.65 ms（提升 15%）。
- **僵尸开场场景（Zombies opening scene）**：Base Tile 5.7 ms（100%，占用率 ~3）；Tile + ZBin 5.2 ms（91%）；Scalarized Tile 5.1 ms（88%，占用率 ~4.3）；Scalarized Tile + ZBin 4.6 ms（80%，占用率 ~4.3）。

![图：Z-Bin 性能（p39）](figures_cod/page_39.png)

## 8 基于光栅化的剔除（Rasterization based culling）

### 8.1 经典 compute 剔除的问题

经典计算着色器剔除存在精度、遮挡、复杂形状等问题。提出的思路是借鉴经典光栅化延迟渲染：把光源表示为网格（Light Proxy），用保守光栅化进行剔除。

**保守光栅化剔除要点：**

- 光源是一个网格（Light Proxy）
- 对 tile/cluster 做原子写（atomic writes）
- 对 Flat Bit Array 使用 `InterlockedOR lightBit`
- 无硬件支持时也可实现保守光栅化：全分辨率光栅化 + 4×MSAA 加速
- 利用固定管线硬件优化：EarlyZ(HiZ)、Depth Bounds Test(HiZ)、Stencil(HiS)

![图：保守光栅化剔除（p45）](figures_cod/page_45.png)

### 8.2 Tile 光栅化

**单通道（1 pass）：** EarlyZ + Depth Bounds Test，8×8 像素 tile。位于光源网格体积内的像素运行 PS 并 `InterlockOR lightBit` 到 tile。

- 相机在光源网格内部：Z Mode = Greater，渲染 BACKFACES（背面）
- 相机在光源网格外部：Z Mode = LESS_EQUAL，渲染 FRONTFACES（正面），并设置 Depth Bounds Test 为网格 Z 跨度

**双通道（2 passes）：** EarlyZ + Depth Bounds Test + Stencil，用于相机在光源网格外部时做像素级精确测试：第 1 遍 stencil FRONT，第 2 遍 stencil BACK 并运行 PS。

**Tile 光栅化 PS 代码：**

```cpp
// Used on Flat Bit Array
[earlydepthstencil]  // make sure to enable EarlyZ with UAV
void ps_main( const PixelInput pixel )
{
    uint tileIndex = FrustumGrid_TileFromScreenPos( rasterizerScale * pixel.position.xy );
    uint lightIndex = uint( entityID.x );
    const uint lightBit = 1 << ( lightIndex % 32 );   // find correct light bit
    const uint word = lightIndex / 32;
    const uint wordIndex = ( tileIndex * FRUSTUM_GRID_FRAME_WORDS_LIGHTS ) + word;
    {
        InterlockedOr( lightMasksTile[wordIndex], lightBit );  // update light bit
    }
}
```

### 8.3 原子竞争与 Wave 压缩

问题：多个像素对同一 tile 做原子 OR 操作会造成大量原子竞争（25 次 AtomicOR 实际只需 4 次即可标记全部 tile）。解决思路：在 wavefront 内先对相同的 tile/word key 做去重压缩，只在 key 首次出现时执行一次原子操作。

核心是 `WaveCompactValue` 函数：用 `WaveBallot` 与 `WaveReadFirstLane` 迭代找出每个 lane 中具有相同 checkValue 的 lane 掩码，再用 `WavePrefixCountBits` 得到每个 lane 的唯一索引（压缩后 hash==0 的 lane 才执行原子操作）。

```cpp
uint WaveCompactValue( uint checkValue )
{
    ulong mask;
    for ( ; ; )   // Loop until all active lanes removed
    {
        uint firstValue = WaveReadFirstLane( checkValue );
        mask = WaveBallot( firstValue == checkValue );
        if ( firstValue == checkValue ) break;  // exclude these lanes next iteration
    }
    uint index = WavePrefixCountBits( mask );
    return index;
}
```

优化后的 PS：先算 `key = (wordIndex << MAX_LIGHTS_LOG2)`，`hash = WaveCompactValue(key)`，仅当 `hash == 0` 时执行 `InterlockedOr`。

### 8.4 Tile 光栅化性能

3 个全屏光源、240×135 tile（PS4）：

| 算法 | 剔除时间 |
| --- | --- |
| Atomic Raster | 1.44 ms (100%) |
| Atomic Raster + 4xMSAA | 0.27 ms (18%) |
| Atomic Raster + Compaction | 0.36 ms (25%) |
| Atomic Raster + Compaction + 4xMSAA | 0.10 ms (7%) |

最优变体因每次 draw 利用率不足而开始受 setup 限制，需要批处理（batching），并适合与 Async Compute 并行。

### 8.5 Cluster 光栅化

- 保守地在光源网格体积内的 cluster 中标记 lightBit
- 相机在网格内部（凸体）：渲染 BACKFACES，沿 Z 从近平面走到保守背面深度；若有 prepass 的保守深度可提前剔除
- 相机在网格外部（或非凸体）：第 1 遍 MARK（渲染背面，标记与背面保守相交的 cluster）；第 2 遍 WALK（渲染正面，从正面保守深度走直到遇到标记 cluster）

**三角形保守深度：** MARK/WALK 需要三角形的保守深度估计。可用像素导数（`ddx_fine`/`ddy_fine`）估计 w 的边界，也可用三角形顶点深度（`w0/w1/w2` 的 min3/max3）保守估计；需注意导数可能触发 WQM（wave quad matrix）问题。

**Cluster 光栅化性能**（僵尸开场场景 256 光源，60×40×32，PS4）：Atomic Raster 0.90 ms；+4xMSAA 0.51 ms；+Compaction 0.66 ms；+Compaction+4xMSAA 0.32 ms。因 XY 分辨率低导致利用率不足，扩展性比 tile 差，WALK 模式延迟高，同样适合 Async Compute 并行。

![图：Cluster 光栅化（p54）](figures_cod/page_54.png)

## 9 Light Proxy（光源代理）

### 9.1 解析光形的问题

解析光形（analytic light shapes）不遵守遮挡，导致昂贵的过度着色（over-shading），视觉上靠阴影贴图修正。

### 9.2 光源代理

- Light Proxy 几何被紧密裁剪到关卡几何（约 300 三角形）
- 结果是精确的剔除、最小的过度着色
- 为所有固定光源生成代理：保守阴影贴图渲染、CSM 三角化、三角化优化、对 CSM 深度做贪婪平面拟合以生成低三角形代理

### 9.3 有阴影与无阴影代理

- **Shadowed Proxy（有阴影代理）**
- **Un-Shadowed Proxy（无阴影代理）**：用于生成 8×8 tile buffer；若不遮挡，代理相交在视觉上会显得 8×8 网格很"硬"；所有光源需静态阴影贴图，可使用阴影贴图缓存

### 9.4 性能

Light Proxy 适合异步重叠：大部分工作利用 GPU 固定管线；存在长原子队列与长 WALK 循环，可与基于 CS 的剔除任务良好平衡。

- 僵尸开阔场景（光照遮挡少）：默认 16.5 ms → Light Proxies 15.6 ms（提升 0.9 ms）
- 飞船走廊（光照遮挡好）：默认 17.5 ms → Light Proxies 14.4 ms（提升 3.1 ms）

![图：Light Proxy 性能（p69）](figures_cod/page_69.png)

## 10 改进方向

- 将代理扩展到更多渲染实体：复杂形状贴花（decals）、复杂形状反射探针（reflection probes）
- 改进光栅化批处理：按 Z 排序实现高效批处理；按 `lightBit % 32` 分组合并网格；在 `InterlockedOR` 前先做 `WaveAllBitOr(lightBit)`；按 `lightBit % 32` 分组批处理 stencil pass；手动 stencil 写/读到 R32_UINT 纹理（不用 HiS），并在 manualStencil.Store 前做 `WaveAllBitOr`
- 尝试 8xMSAA

## 11 附录（Bonus Slides）

**World 空间加速结构：**

- **Voxel Tree**：世界空间八叉树，每叶是一个 cube/voxel，预计算遮挡（光源被阴影化并限制在其影响体积内）；便于预计算/缓存视锥外 3D 查找；但遍历昂贵（需遍历层级、多次 miss、间接读取），内存消耗高（依分辨率），预计算时间长。
- **Per-mesh Triangle / Texel**：预计算遮挡，允许 per-mesh 查找，按三角形（triID）或纹素（类似 lightmap）存储；内存中等；一旦缓存，在 Forward 中 arguably 最高效；但管线复杂、缓存时间长，是一个未发布的有趣实验。
- **World Based 对比**：128 个带阴影光源时，Clustered F+ 为 13 ms，而 Surface Cached F+（含阴影/背面剔除）为 7 ms。

![图：World Based 加速结构对比（p81）](figures_cod/page_81.png)

## 12 参考资料

[DRO14] Low Level Optimizations for GCN, Michal Drobot, Digital Dragons 2014.
[DRO17] Rendering of Call of Duty: Infinite Warfare, Michal Drobot, Digital Dragons 2017.
[HAR04] Deferred Shading, Shawn Hargreaves, Mark Harris, 2014.
[HEI16] Real-Time Polygonal-Light Shading with Linearly Transformed Cosines, Eric Heitz et al., SIGGRAPH 2016.
[JOH09] Parallel Graphics in Frostbite – Current & Future, Johan Andersson, SIGGRAPH 2009.
[KAS11] Secrets of CryENGINE 3 Graphics Technology, Nickolay Kasyan et al., SIGGRAPH 2011.
[SOU16] The Devil is in the details: idTech 666, Tiago Sousa, SIGGRAPH 2016.
[THI11] Deferred Shading Optimizations, Nicolas Thibieroz, GDC 2011.
[WRO17] Cull That Cone, Bart Wronski, bartwronski.com/2017/04/13/cull-that-cone/.

---

说明：原文为演讲幻灯片，全部 82 页的原页渲染图已保存于 `figures_cod/` 目录（`page_01.png` 至 `page_82.png`），可逐页对照原始图文。本译文中的代码片段按幻灯片原样保留（GCN / HLSL 风格伪代码），关键 LUT 公式已转写为 LaTeX。
