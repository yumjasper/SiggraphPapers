# 近四年 Neural Global Illumination（含注意力/Transformer 类）论文综述

> 整理时间：2026 年 12 月。范围：2022–2026 年以神经网络（尤其是 Transformer/注意力）建模全局光照的代表性工作。组内文件见 [Lighting 索引](../README.md)，PDF 按论文主题保存在本机，不随 Git 同步。

## 一、总体脉络

近四年 Neural GI 的演进可归纳为三条主线：

- **从"逐场景拟合"到"跨场景前馈"**：早期 NeRF/神经辐射缓存多为逐场景优化（scene-specific）；RenderFormer、RADIANT 等用 Transformer 一次训练、跨场景直接渲染。
- **光传输与注意力的类比**：光传输算子 $T$ 把入射辐射传播到下一可见表面，与注意力的 query-key 全局交互高度相似，因此 Transformer 被视为光传输的可学习代理。
- **表示的选择**：三角形 token、点云/对象级 patch token、特征场/辐射缓存、SH/G-buffer 屏幕空间，各自在泛化性、扩展性、动态性之间权衡。

## 二、论文分类与贡献

### A. 跨场景前馈神经渲染（Transformer 直接出图）

这类与 RenderFormer 最相关，也是你问题的核心。

1. **RenderFormer: Transformer-based Neural Rendering of Triangle Meshes with Global Illumination**（SIGGRAPH 2025，Zeng 等，arXiv:2505.21925）
   - 贡献：首次证明可用纯神经管线替代光追/光栅化，无需逐场景训练；把渲染表述为序列到序列转换。
   - 创新：三角形 token 序列 → 视图无关阶段（三角形间光传输）→ 视图相关阶段（光线束 token 交叉注意力解码像素）；基于 3D 空间位置的相对位置编码（改造 RoPE）；CamRay 参数化把 $8\times8$ 光线束编码为 token。
   - 定位：奠基工作，但受限于约 4K 三角形与全注意力 $O(N^2)$。
   - PDF：[arXiv:2505.21925](https://arxiv.org/abs/2505.21925)，中文：`../RenderFormer/V1/RenderFormer_中文.md`。

2. **RenderFormer-V2: Neural Rendering with Heterogeneous Scene Primitives**（ECCV 2026，Zeng 等，arXiv:2609.05738）
   - 贡献：解决 V1 的扩展性与表达能力瓶颈。
   - 创新：希尔伯特曲线排序 + 滑动窗口注意力 + 渲染感知注意力汇聚（attention sink）替代全注意力，可扩展到 10 万+ 图元；支持异构图元（体素、环境贴图、三角面光源）；与解析反射模型无关的神经材质隐编码；SWIN 注意力用于视图相关阶段。
   - PDF：[arXiv:2609.05738](https://arxiv.org/abs/2609.05738)，中文：`../RenderFormer/V2/RenderFormerV2_中文.md`。

3. **RenderFormer++: Scalable and Physics-Informed Feed-Forward Neural Rendering**（arXiv:2606.30380，中科大 Du 等）
   - 贡献：给前馈神经渲染注入物理约束并进一步降复杂度。
   - 创新：PITG（Physics-Informed Transport Guidance）把渲染方程归纳偏置与传输一致性损失注入注意力；HOCT（Hierarchical Object-Centric Tokenization）用可学习 query 交叉注意力把三角形聚合成对象级 token；几何引导解码器。
   - 已收录：其 PDF 保存于 `../RADIANT/References/`；另见 [RenderFormer++ 专题](../RenderFormer/PlusPlus/README.md)。

4. **RADIANT: Object-Centric Feed-Forward Global Illumination**（arXiv:2610.32075，Zhang、Dou、Guo 等，MIT）
   - 贡献：把注意力序列长度与多边形数解耦，强调离散化无关的对象级表示。
   - 创新：每对象固定 32 个表面块（surface-patch）token，天然支持 mesh 与点云；invariant form-factor attention 把 SE(3) 不变的几何距离/法线直接嵌入 query-key 内积，避免 $O(N^2)$ 偏置矩阵；相机光线用深度测试 point splat 引导做主可见性。
   - 结果：600k 步 32.2 dB，比 RenderFormer 高 3.3 dB、比 V2 高 7.6 dB；500 物体场景前向 0.83 s。
   - PDF：`../RADIANT/RADIANT_ObjectCentricFeedForwardGI.pdf`，中文：`../RADIANT/RADIANT_中文.md`。

5. **A Generalizable Light Transport 3D Embedding for Global Illumination / Light Transformer**（arXiv:2510.18189，Bing Xu、Bartlomiej Wronski 等，UCSD/NVIDIA）
   - 贡献：从 3D 场景配置直接学习可泛化的光传输 3D embedding，不依赖光栅化或路径追踪的光照线索。
   - 创新：用可扩展 Transformer（基于 Point Transformer V3 的序列化 patch attention）编码场景点到神经原语；渲染时查询点用最近邻检索 + 交叉注意力局部聚合；显式论证"光传输算子 × 辐射"与注意力的类比；视图/分辨率无关，多视图天然一致；可用于漫反射辐照度、光泽辐射场、路径引导初始化。
   - PDF：`../RelatedNeuralGI/LightTransport3DEmbedding_2510.18189.pdf`。

### B. 注意力/神经表示的动态 GI（逐场景或半动态）

6. **LightFormer: Light-Oriented Global Neural Rendering in Dynamic Scene**（SIGGRAPH 2024，Ren 等，arXiv/DOI 10.1145/3658229）
   - 贡献：面向全动态场景（动态光照、材质、相机、动画物体）的实时 GI。
   - 创新：受 many-lights 启发，把"光源"而非整个场景作为神经表示对象，提升泛化；两阶段：光源生成虚拟点光源并编码为隐式神经光表示（含可见性等 shading clue）；**pixel-light attention** 为每个着色点复合所有光源表示，轻量网络预测最终辐射。
   - PDF：`../RelatedNeuralGI/LightFormer_SIGGRAPH2024.pdf`。

7. **Neural Global Illumination via Superposed Deformable Feature Fields**（SIGGRAPH Asia 2024，Zheng 等，DOI 10.1145/3680528.3687680，ACM 闭源）
   - 贡献：高质量动态 GI，能捕捉焦散、间接高光等高频效果。
   - 创新：用可变形神经特征场（deformable feature fields）隐式建模单个物体/光源对 GI 的影响；在隐空间叠加（superpose）各物体的特征场，配合轻量解码器；能同等地处理发光与非发光物体并自适应汇聚其贡献。
   - 状态：仅 ACM 数字图书馆闭源，无公开 PDF；可从 DOI 页面获取摘要与补充材料。

8. **TransGI: Real-Time Dynamic Global Illumination With Object-Centric Neural Transfer Model**（arXiv:2506.09909，Deng、Han、Fang，清华/华为）
   - 贡献：在实时引擎中实现 <10 ms/帧的动态 GI。
   - 创新：以物体为中心的神经传输模型（MLP 解码器 + 顶点附着隐特征）紧凑表示材质并支持光泽效果；light probe 捕获场景辐射 + 跨探针 radiance-sharing 策略加速探针生成；compute shader + CUDA 神经网络集成。
   - PDF：`../RelatedNeuralGI/TransGI_2506.09909.pdf`。

9. **Geometry-Aware Global Feature Aggregation for Real-Time Indirect Illumination**（arXiv:2508.08826，Gai、Wang、Li，北大）
   - 贡献：屏幕空间实时间接光估计，捕捉远距离间接光。
   - 创新：改造注意力机制，由空间几何特征引导聚合全局信息；单色（逐颜色通道）设计；能处理多变色光源、环境光与纹理表面间的颜色渗透，对新场景泛化。
   - PDF：`../RelatedNeuralGI/GeometryAwareGlobalFeatureAggregation_2508.08826.pdf`。

10. **Dynamic Neural Radiosity with Multi-grid Decomposition**（SIGGRAPH Asia 2024，Su 等，DOI 10.1145/3680528.3687685，ACM 闭源）
    - 贡献：把 neural radiosity 扩展到动态场景。
    - 创新：用显式场景向量 $\mathbf{v}$ 参数化动画状态；把高维特征网格分解为 3D 网格 + 2D 特征平面 + 轻量 MLP，避免维度灾难；单 RTX3090 上 1280×720 >10 fps，帧率约 3.5× 于前人且质量更好。
    - 状态：ACM 闭源；北大机构库标注 Open Access 但未附文件，可从 DOI 页面读全文 HTML。

### C. 神经辐射缓存 / 逆渲染相关（与 GI 紧密相关）

11. **Flash Cache: Reducing Bias in Radiance Cache Based Inverse Rendering**（ECCV 2024，Attal 等，arXiv:2409.05867）
    - 贡献：降低辐射缓存逆渲染中的偏差。
    - 创新：遮挡感知的入射光重要性采样；快速缓存架构作为控制变量（control variate），去除近似偏差，改善镜面反射等复杂光传输下的重建。
    - PDF：`../RelatedNeuralGI/FlashCache_ECCV2024.pdf`。

12. **Neural Inverse Rendering from Propagating Light**（CVPR 2025，Malik、Attal 等）
    - 贡献：首个基于传播光多视角视频的物理神经逆渲染系统。
    - 创新：时间分辨的神经辐射缓存扩展，存储任意点任意方向的无限反弹辐射；配合闪光激光雷达实现强间接光下的 3D 重建、传播光视图合成、直/间接分量分解与时间分辨重打光。
    - PDF：`../RelatedNeuralGI/NeuralInverseRenderingPropagatingLight_CVPR2025.pdf`。

13. **Modular Radiance Transfer**（SIGGRAPH Asia 2011，Loos 等，arXiv 无，作者机构镜像）——虽早于四年窗口，但是"代理几何 + PCA/SVD 低维子空间做 GI"的思想源头，与前几篇一脉相承。
    - 贡献：用简单代理形状（bounce card 式）的紧凑传输算子，运行时扭曲/组合，近似大场景 GI。
    - 创新：光照先验基（SVD 取左奇异向量，明确不做标准 PCA）；隐式光照环境 $\mathbf{L}_{imp}=\mathbf{P}\mathbf{S}\mathbf{V}_m$；约化光场基与接口传播；>475 FPS。
    - PDF/中文：`../PrecomputedLighting/ModularRadianceTransfer/Modular_Radiance_Transfer_2011.pdf` 与 `../PrecomputedLighting/ModularRadianceTransfer/Modular_Radiance_Transfer_中文.md`。

## 三、横向对比（创新点速览）

| 方法 | 表示 | 注意力用法 | 主要突破 |
| --- | --- | --- | --- |
| RenderFormer | 三角形 token | 视图无关 self-attn + 视图相关 cross-attn | 首个跨场景前馈 GI 渲染管线 |
| RenderFormer-V2 | 异构图元 token | 滑窗 + attention sink + SWIN | 10 万+ 图元可扩展性、异构材质/光 |
| RenderFormer++ | 对象级 token | PITG + HOCT 交叉注意力 | 物理一致性 + 层级对象压缩 |
| RADIANT | 32 表面块/对象 | 不变量 form-factor attention + 光线交叉注意力 | 离散化无关、收敛快 5× |
| Light Transport 3D Embedding | 点云神经原语 | 可缩放 Transformer 编码 + 局部交叉注意力解码 | 视图/分辨率无关的可泛化 3D GI |
| LightFormer | 光源的隐式表示 | pixel-light attention | 全动态场景实时 GI |
| TransGI | 物体中心神经传输 | MLP + 探针共享 | <10 ms 实时、支持光泽 |
| Geometry-Aware Agg. | 屏幕空间 G-buffer | 几何引导注意力 | 远距离间接光、多色光 |
| Dynamic Neural Radiosity | 动态辐射场网格 | 网格分解（非注意力） | 动态 GI 快速重建 |
| Flash Cache | 辐射缓存 | 控制变量（非注意力） | 无偏逆渲染 |
| Modular Radiance Transfer | 简单代理形状 | 低秩子空间（SVD/PCA 思想） | 场景无关的模块化 GI |

## 四、结论

- 真正"用注意力做光传输"并走向实用的是 RenderFormer 系列与 RADIANT/LightFormer 这一支：它们把注意力当作可学习的全局光传输算子。
- 关键矛盾始终是"扩展性 vs 保真度"：全注意力表达力强但 $O(N^2)$，因此 V2 的滑窗+sink、RADIANT 的对象级 32 token、++ 的 HOCT、LTM 的局部解码，本质都是用结构化稀疏化降低复杂度。
- 另一条线（neural radiosity、辐射缓存、特征场）更接近"逐场景求解/缓存"，动态性与质量有优势但泛化性弱于前馈派。

## 五、文件清单

本机保存的 PDF（以下是相对本综述的路径）：
- `../RelatedNeuralGI/LightFormer_SIGGRAPH2024.pdf`
- `../RelatedNeuralGI/TransGI_2506.09909.pdf`
- `../RelatedNeuralGI/GeometryAwareGlobalFeatureAggregation_2508.08826.pdf`
- `../RelatedNeuralGI/LightTransport3DEmbedding_2510.18189.pdf`
- `../RelatedNeuralGI/NeuralInverseRenderingPropagatingLight_CVPR2025.pdf`
- `../RelatedNeuralGI/FlashCache_ECCV2024.pdf`
- `../RADIANT/RADIANT_ObjectCentricFeedForwardGI.pdf`（及 `../RADIANT/RADIANT_中文.md`、`../RADIANT/RADIANT_latex.md`、`../RADIANT/figures_radiant/`）

其他专题：
- [RenderFormer 各版本及中文翻译](../RenderFormer/README.md)；[预计算光照和 Modular Radiance Transfer](../README.md)。

闭源索引（无公开 PDF，仅 DOI）：
- Neural Global Illumination via Superposed Deformable Feature Fields — DOI 10.1145/3680528.3687680
- Dynamic Neural Radiosity with Multi-grid Decomposition — DOI 10.1145/3680528.3687685
