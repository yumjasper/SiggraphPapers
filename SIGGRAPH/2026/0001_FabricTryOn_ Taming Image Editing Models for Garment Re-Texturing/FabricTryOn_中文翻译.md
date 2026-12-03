# FabricTryOn：驯服图像编辑模型用于服装重纹理

**JUN MA∗**、**QIAN HE†**、**GAOFENG HE**、**HUANG CHEN**、**CHEN LIU**、**XIAOGANG JIN**、**YIN YANG**、**HUAMIN WANG**

Jun Ma：浙江理工大学，中国 与 Style3D Research，中国；Qian He：浙江大学 CAD&CG 国家重点实验室，中国 与 Style3D Research，中国；Gaofeng He、Huang Chen、Huamin Wang：Style3D Research，中国；Chen Liu：浙江大学 CAD&CG 国家重点实验室，中国 与 Style3D Research，中国；Xiaogang Jin：浙江大学 CAD&CG 国家重点实验室，中国；Yin Yang：犹他大学，美国 与 Style3D Research，中国。

∗ 本工作完成于 Style3D Research 实习期间。
† 项目负责人与通讯作者。

> 原文标题：FabricTryOn: Taming Image Editing Models for Garment Re-Texturing
> 出处：SIGGRAPH Conference Papers '26，2026 年 7 月 19–23 日，美国洛杉矶，共 12 页
> DOI：[10.1145/3799902.3811105](https://doi.org/10.1145/3799902.3811105)　项目页：https://style3d.github.io/fabric_tryon
> 说明：本文为原文完整中文译本，章节、公式与图表编号与原文一一对应；参考文献条目保留英文原貌。

---

## 摘要

在已有服装上尝试不同面料，是数字时尚与计算机图形学中一个应用广泛的问题。一次完整的变换既涉及材料的反射率，也涉及由面料悬垂（drape）带来的几何形变。在本文中，我们聚焦于这一挑战的视觉层面，将面料试穿（fabric try-on）简化为一项重纹理（re-texturing）任务：在保留原始几何与光照的前提下替换服装材料。已有方法通过 3D 或 UV 空间的重建与渲染来完成服装重纹理，因而对重建精度与渲染保真度十分敏感。近期的基于扩散的材料迁移方法，要么缺乏细粒度的几何与材料控制，要么因在合成渲染数据上训练而产生域间差距（domain gap）。我们提出了一个面料试穿框架，利用现代图像编辑模型的生成先验。受多模态扩散变换器（Multimodal Diffusion Transformer, MMDiT）的上下文生成能力启发，我们将服装重纹理重新表述为一个两阶段过程：借助一张中间的材料归一化图像，依次完成面料去除（fabric removal）与面料施加（fabric application）。我们进一步引入了一条基于真实图像的数据整理流水线，以及一种上下文感知的块平铺增强（context-aware tile augmentation）策略，从而能够从单张图像实现连贯且照片级真实的面料试穿。大量实验表明，本方法能够在保留服装几何与光照的同时，实现高质量、可控的面料迁移，而无需昂贵的重建或渲染流水线。

![图 1](images/fig1.png)

图 1：服装重纹理结果。给定一张指定了服装区域的图像和一块面料小样，本方法生成视觉上真实的重纹理服装，既保留服装的几何、光照与图像布局，又忠实地再现面料纹理、图案密度与织物结构。图片来源（经由 Unsplash）：第 1 行第 1 列 © Nathan McDine；第 2 行第 1 列 © Korie Cull；第 2 行第 3 列 © Marcel Strauß。

## 1. 引言

为一件已有服装合成新的面料，是时尚设计、数字内容创作与电子商务中的一项基础任务。与主要解决姿态与形体形变的服装试穿（garment try-on）[Han et al. 2018] 不同，面料试穿（fabric try-on）需要解耦并重组几何、光照与材料外观，因而带来截然不同的挑战。一个完整的方案应当同时包含反射率建模与对物理属性（例如重量、刚度与摩擦）[Baraff and Witkin 1998; Breen et al. 1994] 的建模，而这些属性会引发复杂的几何形变。在本文中，我们将研究范围收窄到材料这一侧面，把面料试穿表述为一个重纹理问题 [Khan et al. 2006; White and Forsyth 2006]。

传统方法依赖精确的 UV 图估计 [Jafarian et al. 2023; Zhan et al. 2024] 或完整的 3D 服装重建 [Li et al. 2025a,d]，这些方法往往存在严重的误差传播，并最终受限于渲染保真度。基于内在图像分解 [Lyu et al. 2025; Zeng et al. 2024b] 或材料编辑 [Cheng et al. 2025; Sharma et al. 2024] 的方法同样不适用于面料试穿，因为它们对终端用户而言不够直观，且难以处理空间变化的材料。近期的基于图像的材料迁移工作利用了基于扩散的生成模型，但它们要么无法保持细粒度的服装几何与纹理对齐 [Cheng et al. 2024; Garifullin et al. 2025]，要么因在渲染数据上对模型进行全量微调而产生高昂的训练成本，并引入合成到真实的域间差距 [Lopes et al. 2025]。大规模生成模型 [Gemini 2023] 的出现开始改变这一局面，其在纹理融合方面展现出有前景的零样本能力（图 2）。然而，这些模型仍受困于不一致的面料尺度与意外的材料混合，限制了它们在面料试穿中的适用性。

![图 2](images/fig2.png)

图 2：Nano-Banana-Pro 的面料试穿结果。给定一张服装图像和一块面料小样，并使用提示词"将所提供的面料施加到服装上，替换原有材料，同时保持服装形状、结构、光照与图像构图不变"，Nano-Banana-Pro 产生了多种输出，但面料尺度不一致，且出现了意料之外的材料混合。

为应对这些挑战，我们提出了一个新的框架，利用现代图像编辑模型中蕴含的丰富生成先验。我们的方法源于这样一个观察：多模态扩散变换器（MMDiT）天然具备强大的上下文生成能力，且只需极少的适配即可被激活 [Huang et al. 2024; Zhang et al. 2025]。我们框架的核心思想包含两个组成部分。首先，通过引入一张中间的材料归一化基础图像，我们将服装重纹理重新表述为一个两阶段过程。其次，我们让最先进的图像编辑模型适配于高质量真实世界数据的整理，并高效地适配于面料操作，从而得到稳健且真实的结果。

具体而言，我们将服装外观建模为几何、光照与空间变化材料的函数，并定义一种规范面料（canonical fabric）为具有均匀纹理的共享反射率模型。随后我们将服装重纹理分解为两个依次进行的阶段：面料去除与面料施加。在面料去除阶段，输入服装的材料被映射到规范面料，同时在不同光照下保留由几何决定的明暗（shading），从而使后续阶段能够稳健、可控地施加面料。

在数据整理方面，我们引入了一条构建于高质量真实世界图像与现代多模态模型之上的自动化流水线，避免依赖 3D 渲染流水线 [Li et al. 2025e; Lopes et al. 2025; Zhang et al. 2024]，从而缩小与真实世界图像之间的域间差距。该流水线包含三个阶段：服装识别、面料提取与去除、以及面料对齐。其核心是利用文本引导的图像编辑来生成一致的面料纹理与材料归一化的服装。为确保稳健性与可扩展性，我们采用视觉语言模型（VLM）进行识别与质量过滤，并引入一种纹理图案密度度量，使面料尺度与输入服装对齐。

有了整理好的数据集，我们训练了一个基于图像编辑框架的两阶段重纹理模型，该模型以视觉与文本输入为条件。模型构建于 MMDiT 之上，利用预训练基础模型的上下文生成能力 [Huang et al. 2024; Zhang et al. 2025]，这些能力只需极少量、高质量的监督即可被激活。我们采用最先进的图像编辑模型作为骨干网络，并通过轻量适配对其进行面向面料去除与面料施加的专门化。

为支持现实中常常不可平铺的面料，我们进一步引入了一种上下文感知的块平铺增强策略，合成无缝、可自平铺的面料图案，从而实现视觉上连贯且可扩展的服装重纹理。我们将贡献总结如下：

1. 我们将面料试穿引入为一个单图像服装重纹理问题，并通过一张中间的材料归一化图像将其重新表述为两阶段过程，以提升稳定性与可控性。
2. 我们利用基于 MMDiT 的图像编辑模型的上下文生成能力，通过轻量适配（无需全量微调）实现高质量的面料操作。
3. 我们引入了一条使用多模态模型的自动化真实图像数据整理流水线，用于服装识别、面料提取与去除以及尺度对齐，避免了来自 3D 渲染数据的合成到真实域间差距。
4. 我们提出了一种上下文感知的块平铺增强策略，将不可平铺的面料小样转换为无缝纹理，支持连贯且可扩展的服装重纹理。

## 2. 相关工作

**服装重纹理（Garment Re-Texturing）。** 为服装施加新面料通常需要恢复 3D 几何、去除原有材料、融合新面料，并在一致的光照下进行渲染。已有方法通过显式的 3D 重建 [Li et al. 2025c,a,d; Sarafianos et al. 2025; Wang et al. 2025] 或 UV 图估计 [Jafarian et al. 2023; Zhan et al. 2024]，再进行纹理施加与渲染。这些流水线对几何或 UV 估计中的误差十分敏感，其视觉质量最终受限于渲染保真度。与之相关的一条服装或物体纹理化研究路线，通常假设可以访问 3D 形状 [Chen et al. 2023; Oechsle et al. 2019; Richardson et al. 2023; Yeh et al. 2024] 或 UV 位置图 [Bensadoun et al. 2024; Liu et al. 2025; Zeng et al. 2024a]，并专注于从图像或文本提示进行纹理合成，而不是在保留原有服装几何与光照条件的前提下替换其材料。服装试穿 [Islam et al. 2024; Lee and Kwak 2025; Zeng et al. 2024c; Zhu et al. 2024] 或迁移 [Brouet et al. 2012; Raj et al. 2018] 方法通常涉及去除原有服装 [Kim et al. 2025] 并合成新的服装 [Ye et al. 2025]，其重点是适应几何与姿态、保持服装外观，而不是在固定几何下对原有服装进行重纹理。与之相对，我们利用现代图像编辑模型的生成先验，直接在图像空间对服装进行重纹理，绕开显式的 3D 建模或渲染，并以可平铺的面料小样作为材料样例。

**纹理与材料获取（Texture and Material Acquisition）。** 从参考图像中获取纹理与空间变化的材料样例，在计算机图形学中已被广泛研究 [Deschaintre et al. 2018; Hao et al. 2023; Lopes et al. 2024; Wu et al. 2018, 2020]。近期的基于扩散的方法进一步推进了这一领域。ControlMat [Vecchio et al. 2024] 引入在 MatSynth 数据集 [Vecchio and Deschaintre 2024] 上训练的图像条件材料生成，并通过滚动扩散（rolled-diffusion）解决可平铺性 [Rodriguez-Pardo et al. 2024; Zhou et al. 2022] 问题。FabricDiffusion [Zhang et al. 2024] 将 MatFusion [Sartor and Peers 2023] 扩展到面料与服装。尽管有这些进展，所合成的材料仍受限于显式的 BRDF 公式与渲染精度，这在建模织物典型的复杂微结构与反射行为时限制了照片级真实感 [Yu et al. 2025]。我们并不为渲染流水线提取通用的材料模型，而是利用生成式图像先验在图像空间中直接捕获高质量的面料小样，随后用其构建面料—服装监督对，以训练我们的面料试穿模型。

**材料编辑与迁移（Material Editing and Transfer）。** 在保留几何与光照的条件下进行图像空间材料编辑，是计算机图形学与视觉中的一个基础问题 [Khan et al. 2006]。许多方法 [Cheng et al. 2025; Delanoy et al. 2022; Sharma et al. 2024; Subias and Lagunas 2023] 专注于编辑材料属性，例如反照率（albedo）、粗糙度、金属度与透明度。与之相对，材料迁移旨在用新的样例替换原有材料。ZeST [Cheng et al. 2024] 使用基于扩散的修复（inpainting）流水线，结合 ControlNet [Zhang et al. 2023] 与 IP-Adapter [Ye et al. 2023]，将光照、几何与材料样例整合起来。MaTe [Huang et al. 2025] 在基于 DiT 的框架中通过多模态注意力改进了这种融合。MaterialFusion [Garifullin et al. 2025] 通过能量引导的 DDIM 反演方案 [Song et al. 2020] 平衡迁移的材料属性与原物体特征，而 MatSwap [Lopes et al. 2025] 则在合成数据上以法线图与辐照度图为引导微调扩散模型。尽管有这些进展，现有方法对材料尺度的控制有限，且难以实现细粒度的面料—服装融合，其原因在于预训练模型中的特征纠缠或合成到真实的域间差距。我们通过在真实世界数据上借助强大的图像编辑模型进行上下文学习来应对这些挑战。

**图像生成与编辑（Image Generation and Editing）。** 近期的图像生成基础模型已从基于 UNet 的架构 [Podell et al. 2023; Rombach et al. 2022] 演进到扩散变换器（Diffusion Transformer, DiT）[Esser et al. 2024; Peebles and Xie 2023]，从而实现更具表达力的建模并推动图像编辑能力的发展 [Hertz et al. 2022; Huberman-Spiegelglas et al. 2024; Kulikov et al. 2025; Meng et al. 2021; Wallace et al. 2023]。控制机制也类似地从特征加法 [Mou et al. 2024; Zhang et al. 2023] 发展到 token 拼接 [Tan et al. 2025]。利用基于注意力的 token 相关性，若干工作采用上下文学习 [Li et al. 2025b] 来实现一致的图像生成与编辑。IC-LoRA [Huang et al. 2024] 揭示了文本到图像的 DiT 天然支持上下文生成，只需极少的 LoRA 微调即可实现连贯的多面板输出。ICEdit [Zhang et al. 2025] 通过在 FLUX-Fill [Black Forest 2024] 上构建一个基于修复的框架，将这一洞见扩展到图像编辑。Kontext [Black Forest 2025] 通过拼接上下文图像与目标图像的 token，并在文本到图像与图像到图像任务上联合微调 FLUX [Black Forest 2024]，实现细粒度的局部与生成式编辑。Qwen-Image-Edit [Qwen 2025a] 通过增强的语义引导与可扩展的位置编码进一步提升了编辑质量，而 Nano-Banana-Pro [Gemini 2023] 与 GPT-Image [OpenAI 2025] 等闭源模型也展现出强大的文本引导编辑性能。我们利用预训练图像编辑模型进行服装重纹理，借助其生成先验实现高效的数据整理与对面料操作的快速适配。

## 3. 方法

在本文中，我们研究如何通过在图像空间中隐式建模几何、光照与材料，使现代图像编辑模型适配于面料试穿，从而直接产出重纹理后的服装，而无需传统图形学流水线中的显式分解。如图 3 所示，给定一张带有服装掩码的输入图像和一块面料小样，本方法生成重纹理后的服装，使其自然地将新面料与原有服装融合。本节中，我们首先将面料试穿问题形式化（第 3.1 节），随后介绍数据整理流水线（第 3.2 节），接着给出服装重纹理流水线（第 3.3 节）与用于合成无缝面料小样的块平铺增强策略（第 3.4 节）。

![图 3](images/fig3.png)

图 3：所提出的两步服装重纹理框架总览。面料去除与面料施加共享同一个 Qwen-Image-Edit 基础模型，但彼此独立训练。为清晰起见，我们只详细展示其中一个模块，并省略了噪声 latent 输入。块平铺增强是一个可选模块，将输入面料转换为无缝平铺块。详细提示词见补充材料。

### 3.1 问题定义

给定一张输入服装图像 $I$ 和一块面料小样，我们的目标是用新面料对服装进行重纹理，同时保留其几何、光照与整体布局。我们首先引入外观模型，然后表述面料去除与面料施加，最后论证我们采用两步生成建模策略的理由。

**外观模型（Appearance Model）。** 我们遵循图形学中标准的图像成像公式来建模服装外观。具体而言，像素位置 $x$ 处的观测图像 $I(x)$ 由下式给出：

$$
I(x) = R\big(G(x),\, L,\, M(x)\big), \tag{1}
$$

其中 $G$ 表示服装几何，$L$ 表示场景光照，$M$ 用一张二维图像隐式建模空间变化的材料属性（例如反照率与高光响应），$R(\cdot)$ 表示渲染函数。

**面料去除（材料归一化，Fabric Removal / Material Normalization）。** 给定一张服装图像 $I$（其光照 $L$ 未知）和一张面料材料图像 $M$，我们的首要目标是去除面料特有的外观变化，同时保留由几何决定的明暗。为此，我们将原始面料 $M$ 映射到一种规范面料 $M_c$，它表示具有均匀纹理（恒定反照率）的共享材料反射率模型。由此得到的材料归一化外观为：

$$
I_{base}(x) = R\big(G(x),\, L,\, M_c\big). \tag{2}
$$

该表示去除了依赖材料的反射率差异与纹理图案，同时保留了在原始光照下由服装几何引起的明暗效果。

**面料施加（服装纹理化，Fabric Application / Garment Texturing）。** 给定一张目标面料图像 $M'$，我们合成重纹理后的服装图像：

$$
I'(x) = R\big(G(x),\, L,\, M'(x)\big). \tag{3}
$$

这一表述实现了灵活的面料迁移，允许在保持一致几何与光照的同时，替换材料属性与纹理图案。

**两步重纹理（Two-Step Re-Texturing）。** 使用生成模型时，我们可以直接将服装重纹理表述为逼近条件分布 $p(I' \mid I, M')$，即从输入服装图像 $I$ 与目标面料 $M'$ 一步预测出重纹理图像 $I'$。然而，相同的图像外观可能源自服装几何 $G$、光照 $L$ 与原始材料 $M$ 的不同组合，当施加新材料 $M'$ 时会导致歧义与不一致的结果。为缓解这种歧义并缩小有效的搜索空间，我们引入一张中间的材料归一化图像 $I_{base}$，并将任务分解为两步过程。具体而言，我们逼近联合分布：

$$
p(I', I_{base} \mid I, M') = p(I_{base} \mid I)\, p(I' \mid I_{base}, M'), \tag{4}
$$

它自然地对应于依次进行的面料去除与面料施加。这种因式分解把几何与光照从材料变化中分离出来，使服装重纹理更加稳定、可控。

### 3.2 数据整理

为训练我们的两步重纹理框架，我们构建监督数据，每条样本由一张服装图像 $I$、一张材料归一化图像 $I_{base}$、一个面料样例 $M'$ 和一张重纹理图像 $I'$ 构成。我们不依赖通过 3D 建模与渲染生成的合成数据 [Lopes et al. 2025]，而是直接对高质量真实世界图像建模，以避免引入合成到真实的域间差距。具体而言，我们收集真实服装图像 $I'$，从中提取面料样例 $M'$ 并获得材料归一化图像 $I'_{base}$。由于 $I_{base} = I'_{base}$ 且 $p(I_{base} \mid I) = p(I'_{base} \mid I')$，我们可以在不需要成对输入 $I$ 的情况下，独立地建模 $p(I_{base} \mid I)$ 与 $p(I' \mid I_{base}, M')$。

我们的数据整理流水线包含服装识别、面料提取与去除、以及面料对齐三个阶段，如图 4 所示。该流水线构建于现代多模态模型之上，详细的提示词策略见补充材料。

![图 4](images/fig4.png)

图 4：数据整理流水线。我们的自动化数据整理流水线包含三个依次进行的阶段：服装识别、面料去除与提取、以及面料对齐。详细提示词与实现细节见补充材料。

**服装识别（Garment Identification）。** 给定一张服装图像 $I'$，我们首先识别目标服装。具体而言，我们使用 Qwen2.5-VL [Qwen 2025b] 进行基于 VLM 的分类，以确定图像中的主要服装类别，然后应用 Grounded SAM [Ren et al. 2024] 获取精确的分割掩码。这种组合提升了服装定位的稳健性，并为后续处理提供了可靠的掩码。

**面料提取与去除（Fabric Extraction and Removal）。** 为获得面料小样与材料归一化图像，我们采用 Nano-Banana-Pro，其在质量与可靠性方面优于其他文本引导的编辑模型。随后我们应用 Qwen2.5-VL 进行结果过滤，以确保视觉质量以及与服装图像的一致性。如图 5 所示，我们将本方法与其他替代方法进行比较。在面料提取方面，FabricDiffusion 需要手工裁剪，且常常产生错位或过度平滑的纹理。在面料去除方面，我们的材料归一化图像比 ZeST 和 MaTe 中使用的灰度表示更干净，也比 MatSwap 中通过 RGB↔X [Zeng et al. 2024b] 得到的辐照度图更忠实。由此得到的高质量监督数据更好地契合我们的表述，并有助于有效训练服装重纹理模块。

![图 5](images/fig5.png)

图 5：本方法数据整理流水线中在面料提取与面料去除上的对比。使用 Nano-Banana-Pro，我们获得了对齐良好、具备细粒度细节的面料小样，而无需手工裁剪。我们的材料归一化图像保留了清晰的服装结构与整体图像布局，同时有效去除了面料纹理。

**面料对齐（Fabric Alignment）。** 保持面料小样与服装之间的物理尺度一致性，是重纹理中的一项关键挑战。为此，我们首先将面料图像缩放至与服装图像相同的高度，并施加一个尺度因子 $s$ 以确保纹理密度一致。补充材料中给出了一个示例。为自动化这一过程，我们评估一组均匀采样的离散尺度集合，并选择使平铺面料与服装区域之间 DISTS 度量 [Ding et al. 2020] 最小的那个。最终经过缩放与加掩码的面料图像即为训练用的面料样例 $M'$。

### 3.3 服装重纹理

有了整理好的数据集，我们基于最先进的图像编辑框架训练一个两步服装重纹理模型，该模型学习以视觉与文本输入为条件的图像分布。条件图像 token 与文本 token 通过拼接整合，并由 MMDiT 模块处理。如 [Huang et al. 2024; Zhang et al. 2025] 所示，预训练基础模型已经具备上下文生成能力，只需一小套精心整理的监督即可被激活。我们采用 Qwen-Image-Edit [Qwen 2025a] 作为基础模型，它支持多图像编辑且具有更强的一致性。图 3 展示了我们的训练流水线，其中面料去除与面料施加使用两个独立的 LoRA [Hu et al. 2021; Ryu 2022] 模块分别训练。

对于面料去除，我们将服装掩码编码为叠加在输入图像上的红色边界，形成控制图像 $I_{red}$。与"图像 + 独立掩码"的双路控制相比，这种单图编码以更低的成本提供了高效的结构引导。我们使用修正流匹配（rectified flow matching）[Esser et al. 2024; Lipman et al. 2022] 训练一个经 LoRA 适配的图像编辑模型来学习目标图像的速度场：设 $z_0$ 为目标图像的 latent，$z_1 \sim \mathcal{N}(0, I)$ 为噪声 latent，$t \in [0, 1]$，速度场为 $v_t = dz_t/dt = z_1 - z_0$，$z_t = t\,z_1 + (1-t)\,z_0$。令 $v_{\theta_r}$ 表示以控制图像 $I_{red}$ 的 latent $z_{red}$ 为条件的速度场模型，$\theta_r$ 为可训练的 LoRA 参数，$h$ 为来自 Qwen2.5-VL 的语义引导 latent。训练目标为：

$$
\mathcal{L}(\theta_r) = \mathbb{E}_{z_0, z_1, t}\,\big\|\, v_{\theta_r}(z_t, t, h, z_{red}) - v_t \,\big\|_2^2. \tag{5}
$$

对于面料施加，控制输入由材料归一化服装图像 $I_{base}$ 和面料样例 $M'$ 组成。训练时，面料被预先缩放到与目标服装匹配；而在推理时，尺度可由用户调整。设 $z_b$ 与 $z_m$ 分别表示 $I_{base}$ 与 $M'$ 的编码 latent。我们用以下目标训练另一个参数为 $\theta_a$ 的 LoRA 模块：

$$
\mathcal{L}(\theta_a) = \mathbb{E}_{z_0, z_1, t}\,\big\|\, v_{\theta_a}(z_t, t, h, z_b, z_m) - v_t \,\big\|_2^2. \tag{6}
$$

训练时，两个步骤独立并行训练；推理时，它们依次施加以产生重纹理结果。

### 3.4 块平铺增强

现实面料试穿中一个常见的挑战是面料小样往往不可平铺，这常常在重纹理后产生可见的伪影。尽管生成式基础模型偶尔能表现出自动融合，但这种行为并不稳定，多数情况下伪影依然存在（图 8）。

为解决这一问题，我们引入了一个新的块平铺增强模块（图 6）。我们首先将面料中心裁剪成正方形，然后将其切成四块并重新排列，使切边构成外边界。中心区域使用 FLUX-Fill 在外边界约束下进行修复（inpaint）[Cohen et al. 2003; Lagae and Dutré 2006; Sartor and Peers 2024]，从而得到可自平铺的面料。与合成多样纹理的已有工作 [Lagae and Dutré 2005; Sartor and Peers 2024] 不同，我们的目标是保持对原始面料的忠实。虽然 FLUX-Fill 基础模型凭借其上下文感知先验能够生成平滑的图案，但它倾向于过度平滑细粒度的织物细节（图 8）。为更好地保持面料特征，我们训练一个 LoRA $\phi$ 进行域适配。设 $z_i$ 表示带掩码的输入 latent，$m$ 为掩码，$c$ 为文本提示编码，则训练目标为：

$$
\mathcal{L}(\phi) = \mathbb{E}_{z_0, z_1, t}\,\big\|\, v_{\phi}(z_t, z_i, t, m, c) - v_t \,\big\|_2^2. \tag{7}
$$

![图 6](images/fig6.png)

图 6：块平铺增强流水线。将一块不可平铺的方形面料沿对角线切开并重新排列，使切边构成边界。我们先对中心区域进行修复，再将结果平铺为 2×2 网格，并裁剪—旋转菱形区域使其与原方向对齐。最终面料可无缝平铺，且面积比输入大 2×2 倍。掩码表示生成的区域，其余区域保留原始图案。

由于该操作不可避免地会给原始面料纹理带来细微变化，我们将块平铺增强视为整体流水线中的一个可选组件。

## 4. 实验

在本节中，我们首先介绍数据集与度量指标（第 4.1 节），随后给出与材料迁移方法（第 4.2 节）及块平铺增强策略（第 4.3 节）的对比，接着给出消融研究（第 4.4 节）与用户研究（第 4.5 节），更多细节与结果请读者参阅补充材料。

### 4.1 数据集与度量指标

我们分别评估服装重纹理与块平铺增强，因为块平铺增强是可选的，其影响可能无法被重纹理指标所捕捉。对于服装重纹理，我们收集 200 组筛选后的三元组（由一张服装图像、一个面料样例和一张材料归一化图像构成）用于训练。评估时，我们使用 30 张服装图像和 30 块具有预设尺度的面料小样。面料保真度（fabric fidelity）通过重纹理后的服装区域与缩放后的面料样例之间的 DISTS [Ding et al. 2020] 来度量。内容保持（content preservation）通过对重纹理图像与输入图像均施加面料去除模块，并计算两者之间的 LPIPS [Zhang et al. 2018] 来评估。我们进一步计算生成图像与真实世界训练图像之间的 KID，以评估整体真实感。对于块平铺增强，我们在 80 张面料图像上训练模型。评估时，我们另外收集 250 张面料图像，并将每张图像随机裁剪出四个变体，得到 1000 个测试样本。我们使用 TexTile [Rodriguez-Pardo et al. 2024] 评估可平铺性，并通过 CLIP-Score [Radford et al. 2021] 度量面料保真度。

### 4.2 服装重纹理对比

由于已有服装重纹理方法的代码 [Jafarian et al. 2023; Zhan et al. 2024] 不可获得，我们主要将本方法与三种开源材料迁移方法进行对比。定性与定量结果分别见图 7 和表 1。本方法在面料保真度与内容保持方面取得了明显更好的性能。以深度（ZeST）、表面法线（MatSwap）或注意力特征（MaterialFusion）为条件，常常导致细粒度几何细节的丢失；而在 IP-Adapter 引导下，所有基线方法都难以维持一致的面料纹理。

![图 7](images/fig7.png)

图 7：与材料迁移方法的对比。本模型使用带掩码的面料样例，而基线方法接收完全平铺的面料，因为白色背景区域会削弱其流水线中的 IP-Adapter 特征注入。注意，所有基线方法都受制于其依赖的、规模更小且能力更弱的生成基础模型（SD v1.5 或 SDXL）。

表 1：面料试穿的定量评估。DISTS 度量面料保真度，LPIPS 评估内容保持，KID 评估整体真实感。对于用户研究，我们为每种基线方法收集 100 个成对样本，在九种方法上共得到 900 次评估。数值表示每种基线被偏好于本方法的投票百分比；SD 方法的"0.0"表示零偏好票；本方法（Ours）的"–"表示自我比较不适用。

| 方法 | 基础模型 | 策略 | 训练 | DISTS↓ ×100 | LPIPS↓ ×100 | KID↓ ×1000 | 试穿成功率 | 面料保真 | 内容保持 |
|---|---|---|---|---|---|---|---|---|---|
| MatSwap | SD v1.5 | – | 全模型 | 24.68±2.41 | 13.97±8.00 | 12.43±2.08 | 0.0 | 0.0 | 0.0 |
| ZeST | SDXL | – | – | 26.85±2.78 | 11.45±7.54 | 11.21±2.44 | 0.0 | 0.0 | 0.0 |
| MaterialFusion | SD v1.5 | – | – | 27.81±3.38 | 14.02±6.61 | 13.79±1.86 | 0.0 | 0.0 | 0.0 |
| GPT-Image-1.5 | – | 2-Step | – | 20.97±3.57 | 18.62±8.62 | 8.66±0.90 | 11.2 | 14.7 | 6.4 |
| Nano-Banana-Pro | – | 2-Step | – | 16.07±4.16 | 8.89±4.89 | 9.51±0.82 | 23.5 | 38.8 | 22.5 |
| Kontext | – | 2-Step | LoRA | 22.65±3.75 | 11.45±5.18 | 10.70±2.09 | 15.5 | 13.0 | 13.0 |
| Qwen-Image-Edit | – | 1-Step | – | 27.71±9.15 | 8.19±4.84 | 10.90±1.99 | 5.7 | 10.3 | 7.4 |
| Qwen-Image-Edit | – | 2-Step | – | 22.84±7.30 | 9.95±5.51 | 11.15±2.04 | 6.8 | 5.8 | 8.2 |
| Qwen-Image-Edit | – | 1-Step | LoRA | 21.99±6.60 | 7.96±5.29 | 11.12±2.20 | 35.3 | 31.0 | 40.0 |
| **Ours** | Qwen-Image-Edit | 2-Step | LoRA | **20.01±4.28** | **6.80±3.56** | 10.34±2.10 | – | – | – |

![表 1](images/table1.png)

表 1：在面料试穿上的定量评估（原表扫描件）。

### 4.3 块平铺增强对比

我们在图 8 和表 2 中将块平铺增强模块与现有方法进行比较。我们计算 CLIP-Score 与 TexTile 的平均排名，以评估面料保真度与可平铺性之间的平衡。Offset-Blend 与 Tiled-Diffusion 仅修改边界区域，因而获得最高的 CLIP-Score，但在平铺边缘附近的大重复图案上表现不佳。使用我们菱形掩码的 FLUX-Fill 获得第二好的排名，但往往过度平滑纹理（Case 2），而使用 ControlMat 的十字掩码进一步降低了性能。采用 self / wang / dual 平铺的 Content-Aware-Tiles（CAT）显著改变了原始面料，导致 CLIP-Score 偏低，因为它优先考虑多样性并严重依赖生成图案来进行平铺。更多示例见补充材料。

![图 8](images/fig8.png)

图 8：块平铺增强的对比。第 1 列为 2×2 平铺的输入面料，第 2–5 列为不同方法得到的平铺重复单元。红色虚线框标出与输入面料对齐的区域，黑色框突出高频细节。我们的重纹理模型偶尔能从带接缝的输入面料中自动融合图案（第 6–7 列），但在使用块平铺增强后的面料时产生更连贯的结果（第 8–9 列）。

表 2：块平铺增强的定量结果（数值经 ×100 缩放）。CLIP-Score 与 TexTile 中的括号数字表示各方法的排名。

| 方法 | 平均排名↓ | CLIP-Score↑ | TexTile↑ |
|---|---|---|---|
| Original Fabric | – | – | (11) 56.45±18.34 |
| **Ours (diamond)** | **3.0** | (3) 95.02±2.11 | (3) 67.33±9.01 |
| FLUX-Fill (diamond) | 4.0 | (4) 94.66±2.11 | (4) 66.09±10.52 |
| FLUX-Fill (cross) | 6.5 | (6) 93.94±3.94 | (7) 63.23±13.21 |
| Tiled-Diffusion | 6.0 | (2) 95.82±3.05 | (10) 56.85±17.14 |
| CAT (self-tiling) | 7.0 | (8) 89.69±6.08 | (6) 63.41±11.32 |
| CAT (wang-tiling) | 5.5 | (9) 89.29±4.21 | (2) 68.40±7.91 |
| CAT (dual-tiling) | 5.5 | (10) 87.85±4.64 | (1) 68.73±7.65 |
| Offset-Blend | 4.5 | (1) 97.69±1.59 | (8) 62.63±13.41 |
| Edge-Mirroring | 8.0 | (7) 93.16±2.55 | (9) 58.07±11.63 |
| Image-Quilting | 5.0 | (5) 93.95±2.55 | (5) 63.93±10.01 |

![表 2](images/table2.jpg)

表 2：块平铺增强的定量结果（原表扫描件）。

### 4.4 消融研究

我们从三个设计维度评估服装重纹理模型：一步与两步的表述、LoRA 微调、以及基础模型的选择。定性与定量结果见图 10 和表 1。若去掉两步表述，带 LoRA 的 Qwen 常常在输入面料与原有服装之间产生材料混合（Case 2、4、5）。以 Kontext 作为基础模型并加 LoRA，能够实现面料试穿，但细粒度细节（Case 4）与形状保持（Case 5）更差。不使用 LoRA 时，所有图像编辑模型（Qwen、GPT 与 Banana）要么丢失几何细节（Case 2 中的褶皱），要么只是叠加面料而未真正融合（Case 1 中的 GPT 与 Banana），要么保留不自然的接缝（Case 5 中的 Qwen 与 Banana），结果更接近面料样例本身而非目标服装，从而导致较低的 DISTS。值得注意的是，尽管不带 LoRA 的 Qwen 表现不如闭源模型，但经过 LoRA 微调后，它稳定地优于所有基线，验证了我们适配策略在解耦与重组面料和几何方面的有效性。

![图 10](images/fig10.jpg)

图 10：消融研究示例。我们的最终配置（Qwen-Image-Edit + 两步表述 + LoRA 微调）在去除原始面料、保留服装几何、光照与图像布局、以及无缝融合新面料方面取得了最佳结果。

### 4.5 用户研究

我们以成对方式开展用户研究，将本方法与其他方法进行比较 [Wang et al. 2023]。每个成对样本包含一张由本方法生成的结果和一张由竞争方法生成的结果。参与者被要求根据三项标准从每一对中选择更受偏好的结果：试穿成功率、面料保真度与内容保持。每次比较都提供一个"无明显偏好"选项。我们共收集了 20 名用户的反馈。每名用户对 9 种竞争方法中的每一种评估 5 个样本，即每人 45 个比较对。如表 1 所示，在全部三项评估标准上，本方法相对于所有基线方法都获得了明显的用户偏好。

## 5. 结论与讨论

在本文中，我们通过利用现代图像编辑模型的生成先验，研究了基于外观的面料试穿。通过将服装重纹理分解为一个带有中间材料归一化表示的两阶段过程，本方法实现了材料、几何与光照的有效解耦与重组。我们提出了一条自动化的数据整理流水线，以及一种能够从有限数据中激活上下文生成的轻量适配策略，并辅以一个提升视觉连贯性的块平铺增强模块。在不依赖显式重建或渲染的情况下，我们的方法达到了最先进的面料试穿质量，并能 readily 扩展到更强大的基础模型。

**局限性（Limitations）。** 我们的工作聚焦于材料外观，未对面料悬垂或由物理属性主导的几何形变进行建模。我们处理的是面料的重纹理，而处理域间差距更大的非面料材料仍然是一项局限。尽管我们的方法对输入服装施加了材料归一化，但它在面料厚度上仍存在困难。如图 9 所示，厚度线索在服装几何与面料材料之间可能产生歧义：当施加薄面料时，重纹理结果可能过厚，反之对于厚重或毛绒面料则可能过薄。卷曲的面料也可能被误解为纹理而非几何。更一般地，我们的方法不支持局部材料编辑，也不支持几何高度复杂的服装。最后，与基于 3D 的方法不同，它无法实现多视角一致的重纹理，也无法对单块裁片（sewing pattern）进行细粒度控制。

![图 9](images/fig9.png)

图 9：局限性示例。从左到右依次为：材料归一化的毛绒外套、重纹理后的毛绒外套、面料试穿结果、以及卷曲面料的试穿结果。

## 致谢

Xiaogang Jin 受国家自然科学基金资助（Grant: U25A20440, 62472373）。

## 参考文献

[1] David Baraff and Andrew Witkin. 1998. Large steps in cloth simulation. In Proceedings of the 25th Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH '98). Association for Computing Machinery, 43–54.

[2] Raphael Bensadoun, Yanir Kleiman, Idan Azuri, Omri Harosh, Andrea Vedaldi, Natalia Neverova, and Oran Gafni. 2024. Meta3dtexturegen: Fast and consistent texture generation for 3d objects. arXiv preprint arXiv:2407.02430 (2024).

[3] Black Forest. 2024. FLUX. https://github.com/black-forest-labs/flux. Official inference repository for FLUX.1 models.

[4] Black Forest. 2025. FLUX.1 Kontext: Flow Matching for In-Context Image Generation and Editing in Latent Space. arXiv preprint arXiv:2506.15742 (2025).

[5] David E. Breen, Donald H. House, and Michael J. Wozny. 1994. Predicting the drape of woven cloth using interacting particles. In Proceedings of the 21st Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH '94). Association for Computing Machinery, 365–372.

[6] Remi Brouet, Alla Sheffer, Laurence Boissieux, and Marie-Paule Cani. 2012. Design preserving garment transfer. ACM Transactions on Graphics 31, 4 (2012), Article–No.

[7] Dave Zhenyu Chen, Yawar Siddiqui, Hsin-Ying Lee, Sergey Tulyakov, and Matthias Nießner. 2023. Text2tex: Text-driven texture synthesis via diffusion models. In Proceedings of the IEEE/CVF International Conference on Computer Vision. 18558–18568.

[8] Ta-Ying Cheng, Prafull Sharma, Mark Boss, and Varun Jampani. 2025. MARBLE: Material Recomposition and Blending in CLIP-Space. In Proceedings of the Computer Vision and Pattern Recognition Conference. 13061–13071.

[9] Ta-Ying Cheng, Prafull Sharma, Andrew Markham, Niki Trigoni, and Varun Jampani. 2024. Zest: Zero-shot material transfer from a single image. In European Conference on Computer Vision. Springer, 370–386.

[10] Michael F Cohen, Jonathan Shade, Stefan Hiller, and Oliver Deussen. 2003. Wang tiles for image and texture generation. ACM transactions on graphics (TOG) 22, 3 (2003), 287–294.

[11] Johanna Delanoy, Manuel Lagunas, Jorge Condor, Diego Gutierrez, and Belén Masia. 2022. A Generative Framework for Image-based Editing of Material Appearance using Perceptual Attributes. In Computer Graphics Forum, Vol. 41. Wiley Online Library, 453–464.

[12] Valentin Deschaintre, Miika Aittala, Fredo Durand, George Drettakis, and Adrien Bousseau. 2018. Single-imagesvbrdf capture with a rendering-aware deep network. ACM Transactions on Graphics (ToG) 37, 4 (2018), 1–15.

[13] Keyan Ding, Kede Ma, Shiqi Wang, and Eero P Simoncelli. 2020. Image quality assessment: Unifying structure and texture similarity. IEEE transactions on pattern analysis and machine intelligence 44, 5 (2020), 2567–2581.

[14] Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller, Harry Saini, Yam Levi, Dominik Lorenz, Axel Sauer, Frederic Boesel, et al. 2024. Scaling rectified flow transformers for high-resolution image synthesis. In Forty-first international conference on machine learning.

[15] Kamil Garifullin, Maxim Nikolaev, Andrey Kuznetsov, and Aibek Alanov. 2025. MaterialFusion: High-Quality, Zero-Shot, and Controllable Material Transfer with Diffusion Models. arXiv preprint arXiv:2502.06606 (2025).

[16] Gemini. 2023. Gemini: a family of highly capable multimodal models. arXiv preprint arXiv:2312.11805 (2023).

[17] Xintong Han, Zuxuan Wu, Zhe Wu, Ruichi Yu, and Larry S Davis. 2018. VITON: An image-based virtual try-on network. In Proceedings of the IEEE conference on computer vision and pattern recognition. 7543–7552.

[18] Guoqing Hao, Satoshi Iizuka, Kensho Hara, Edgar Simo-Serra, Hirokatsu Kataoka, and Kazuhiro Fukui. 2023. Diffusion-based Holistic Texture Rectification and Synthesis. In SIGGRAPH Asia 2023 Conference Papers. 1–11.

[19] Amir Hertz, Ron Mokady, Jay Tenenbaum, Kfir Aberman, Yael Pritch, and Daniel Cohen-Or. 2022. Prompt-to-prompt image editing with cross attention control. arXiv preprint arXiv:2208.01626 (2022).

[20] Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. 2021. Lora: Low-rank adaptation of large language models. arXiv preprint arXiv:2106.09685 (2021).

[21] Lianghua Huang, Wei Wang, Zhi-Fan Wu, Yupeng Shi, Huanzhang Dou, Chen Liang, Yutong Feng, Yu Liu, and Jingren Zhou. 2024. In-context lora for diffusion transformers. arXiv preprint arXiv:2410.23775 (2024).

[22] Nisha Huang, Henglin Liu, Yizhou Lin, Kaer Huang, Chubin Chen, Jie Guo, Tong-yee Lee, and Xiu Li. 2025. MaTe: Images Are All You Need for Material Transfer via Diffusion Transformer. In Proceedings of the IEEE/CVF International Conference on Computer Vision. 15117–15126.

[23] Inbar Huberman-Spiegelglas, Vladimir Kulikov, and Tomer Michaeli. 2024. An edit friendly ddpm noise space: Inversion and manipulations. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 12469–12478.

[24] Tasin Islam, Alina Miron, Xiaohui Liu, and Yongmin Li. 2024. Deep learning in virtual try-on: A comprehensive survey. IEEE Access 12 (2024), 29475–29502.

[25] Yasamin Jafarian, Tuanfeng Y Wang, Duygu Ceylan, Jimei Yang, Nathan Carr, Yi Zhou, and Hyun Soo Park. 2023. Normal-guided garment UV prediction for human re-texturing. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 4627–4636.

[26] Erum Arif Khan, Erik Reinhard, Roland W Fleming, and Heinrich H Bülthoff. 2006. Image-based material editing. ACM Transactions on Graphics (TOG) 25, 3 (2006), 654–663.

[27] Sehyun Kim, Hye Jun Lee, Jiwoo Lee, and Taemin Lee. 2025. Clothing-Agnostic Pre-Inpainting Virtual Try-On. Electronics 14, 23 (2025), 4710.

[28] Vladimir Kulikov, Matan Kleiner, Inbar Huberman-Spiegelglas, and Tomer Michaeli. 2025. Flowedit: Inversion-free text-based editing using pre-trained flow models. In Proceedings of the IEEE/CVF International Conference on Computer Vision. 19721–19730.

[29] Ares Lagae and Philip Dutré. 2005. A procedural object distribution function. ACM transactions on graphics (TOG) 24, 4 (2005), 1442–1461.

[30] Ares Lagae and Philip Dutré. 2006. An alternative for Wang tiles: colored edges versus colored corners. ACM Transactions on Graphics (TOG) 25, 4 (2006), 1442–1459.

[31] Seungyong Lee and Jeong-gi Kwak. 2025. Voost: A Unified and Scalable Diffusion Transformer for Bidirectional Virtual Try-On and Try-Off. In Proceedings of the SIGGRAPH Asia 2025 Conference Papers. 1–11.

[32] Boqian Li, Xuan Li, Ying Jiang, Tianyi Xie, Feng Gao, Huamin Wang, Yin Yang, and Chenfanfu Jiang. 2025c. Garmentdreamer: 3dgs guided garment synthesis with diverse geometry and texture details. In 2025 International Conference on 3D Vision (3DV). IEEE, 1416–1426.

[33] Lanjiong Li, Guanhua Zhao, Lingting Zhu, Zeyu Cai, Lequan Yu, Jian Zhang, and Zeyu Wang. 2025e. AssetDropper: Asset Extraction via Diffusion Models with Reward-Driven Optimization. In Proceedings of the Special Interest Group on Computer Graphics and Interactive Techniques Conference Conference Papers. 1–11.

[34] Ren Li, Cong Cao, Corentin Dumery, Yingxuan You, Hao Li, and Pascal Fua. 2025a. Single View Garment Reconstruction Using Diffusion Mapping Via Pattern Coordinates. In Proceedings of the Special Interest Group on Computer Graphics and Interactive Techniques Conference Conference Papers. 1–11.

[35] Xuan Li, Chang Yu, Wenxin Du, Ying Jiang, Tianyi Xie, Yunuo Chen, Yin Yang, and Chenfanfu Jiang. 2025d. Dress-1-to-3: Single Image to Simulation-Ready 3D Outfit with Diffusion Prior and Differentiable Physics. ACM Transactions on Graphics (TOG) 44, 4 (2025), 1–16.

[36] Zhong-Yu Li, Ruoyi Du, Juncheng Yan, Le Zhuo, Zhen Li, Peng Gao, Zhanyu Ma, and Ming-Ming Cheng. 2025b. VisualCloze: A Universal Image Generation Framework via Visual In-Context Learning. arXiv preprint arXiv:2504.07960 (2025).

[37] Yaron Lipman, Ricky T Q Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. 2022. Flow matching for generative modeling. arXiv preprint arXiv:2210.02747 (2022).

[38] Jialun Liu, Jinbo Wu, Xiaobo Gao, Jiakui Hu, Bojun Xiong, Xing Liu, Chen Zhao, Hongbin Pei, Haocheng Feng, Yingying Li, et al. 2025. TexGarment: Consistent Garment UV Texture Generation via Efficient 3D Structure-Guided Diffusion Transformer. In Proceedings of the Computer Vision and Pattern Recognition Conference. 26566–26575.

[39] Ivan Lopes, Valentin Deschaintre, Yannick Hold-Geoffroy, and Raoul de Charette. 2025. MatSwap: Light-aware material transfers in images. arXiv preprint arXiv:2502.07784 (2025).

[40] Ivan Lopes, Fabio Pizzati, and Raoul de Charette. 2024. Material palette: Extraction of materials from a single image. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 4379–4388.

[41] Linjie Lyu, Valentin Deschaintre, Yannick Hold-Geoffroy, Miloš Hašan, Jae Shin Yoon, Thomas Leimkühler, Christian Theobalt, and Iliyan Georgiev. 2025. IntrinsicEdit: Precise generative image manipulation in intrinsic space. ACM Transactions on Graphics (TOG) 44, 4 (2025), 1–13.

[42] Chenlin Meng, Yutong He, Yang Song, Jiaming Song, Jiajun Wu, Jun-Yan Zhu, and Stefano Ermon. 2021. Sdedit: Guided image synthesis and editing with stochastic differential equations. arXiv preprint arXiv:2108.01073 (2021).

[43] Chong Mou, Xintao Wang, Liangbin Xie, Yanze Wu, Jian Zhang, Zhongang Qi, and Ying Shan. 2024. T2i-adapter: Learning adapters to dig out more controllable ability for text-to-image diffusion models. In Proceedings of the AAAI Conference on Artificial Intelligence, Vol. 38. 4296–4304.

[44] Michael Oechsle, Lars Mescheder, Michael Niemeyer, Thilo Strauss, and Andreas Geiger. 2019. Texture fields: Learning texture representations in function space. In Proceedings of the IEEE/CVF International Conference on Computer Vision. 4531–4540.

[45] OpenAI. 2025. Introducing 4o Image Generation. https://openai.com/index/introducing-4o-image-generation/.

[46] William Peebles and Saining Xie. 2023. Scalable diffusion models with transformers. In Proceedings of the IEEE/CVF International Conference on Computer Vision. 4195–4205.

[47] Dustin Podell, Zion English, Kyle Lacey, Andreas Blattmann, Tim Dockhorn, Jonas Müller, Joe Penna, and Robin Rombach. 2023. SDXL: Improving latent diffusion models for high-resolution image synthesis. arXiv preprint arXiv:2307.01952 (2023).

[48] Qwen. 2025a. Qwen-image technical report. arXiv preprint arXiv:2508.02324 (2025).

[49] Qwen. 2025b. Qwen2.5-vl technical report. arXiv preprint arXiv:2502.13923 (2025).

[50] Alec Radford, Jong Wook Kim, Chris Hallacy, A. Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, and Ilya Sutskever. 2021. Learning Transferable Visual Models From Natural Language Supervision. In ICML. 8748–8763.

[51] Amit Raj, Patsorn Sangkloy, Huiwen Chang, James Hays, Duygu Ceylan, and Jingwan Lu. 2018. Swapnet: Image based garment transfer. In European Conference on Computer Vision. Springer, 679–695.

[52] Tianhe Ren, Shilong Liu, Ailing Zeng, Jing Lin, Kunchang Li, He Cao, Jiayu Chen, Xinyu Huang, Yukang Chen, Feng Yan, et al. 2024. Grounded sam: Assembling open-world models for diverse visual tasks. arXiv preprint arXiv:2401.14159 (2024).

[53] Elad Richardson, Gal Metzer, Yuval Alaluf, Raja Giryes, and Daniel Cohen-Or. 2023. Texture: Text-guided texturing of 3d shapes. In ACM SIGGRAPH 2023 conference proceedings. 1–11.

[54] Carlos Rodriguez-Pardo, Dan Casas, Elena Garces, and Jorge Lopez-Moreno. 2024. TexTile: A differentiable metric for texture tileability. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 4439–4449.

[55] Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. 2022. High-resolution image synthesis with latent diffusion models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 10684–10695.

[56] Simo Ryu. 2022. Low-rank adaptation for fast text-to-image diffusion fine-tuning. https://github.com/cloneofsimo/lora

[57] Nikolaos Sarafianos, Tuur Stuyck, Xiaoyu Xiang, Yilei Li, Jovan Popovic, and Rakesh Ranjan. 2025. Garment3dgen: 3d garment stylization and texture generation. In 2025 International Conference on 3D Vision (3DV). IEEE, 1382–1393.

[58] Sam Sartor and Pieter Peers. 2023. Matfusion: a generative diffusion model for svbrdf capture. In SIGGRAPH Asia 2023 conference papers. 1–10.

[59] Sam Sartor and Pieter Peers. 2024. Content-aware Tile Generation using Exterior Boundary Inpainting. ACM Transactions on Graphics (TOG) 43, 6 (2024), 1–12.

[60] Prafull Sharma, Varun Jampani, Yuanzhen Li, Xuhui Jia, Dmitry Lagun, Fredo Durand, Bill Freeman, and Mark Matthews. 2024. Alchemist: Parametric control of material properties with diffusion models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 24130–24141.

[61] Jiaming Song, Chenlin Meng, and Stefano Ermon. 2020. Denoising diffusion implicit models. arXiv preprint arXiv:2010.02502 (2020).

[62] J Daniel Subias and Manuel Lagunas. 2023. In-the-wild Material Appearance Editing using Perceptual Attributes. In Computer Graphics Forum, Vol. 42. Wiley Online Library, 333–345.

[63] Zhenxiong Tan, Songhua Liu, Xingyi Yang, Qiaochu Xue, and Xinchao Wang. 2025. Ominicontrol: Minimal and universal control for diffusion transformer. In Proceedings of the IEEE/CVF International Conference on Computer Vision. 14940–14950.

[64] Giuseppe Vecchio and Valentin Deschaintre. 2024. Matsynth: A modern pbr materials dataset. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 22109–22118.

[65] Giuseppe Vecchio, Rosalie Martin, Arthur Roullier, Adrien Kaiser, Romain Rouffet, Valentin Deschaintre, and Tamy Boubekeur. 2024. Controlmat: a controlled generative approach to material capture. ACM Transactions on Graphics 43, 5 (2024), 1–17.

[66] Bram Wallace, Akash Gokul, and Nikhil Naik. 2023. Edict: Exact diffusion inversion via coupled transformations. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 22532–22541.

[67] Yuanhao Wang, Cheng Zhang, Gonçalo Frazão, Jinlong Yang, Alexandru-Eugen Ichim, Thabo Beeler, and Fernando Dela Torre. 2025. GarmentCrafter: Progressive Novel View Synthesis for Single-View 3D Garment Reconstruction and Editing. arXiv preprint arXiv:2503.08678 (2025).

[68] Zhizhong Wang, Lei Zhao, and Wei Xing. 2023. Stylediffusion: Controllable disentangled style transfer via diffusion models. In Proceedings of the IEEE/CVF international conference on computer vision. 7677–7689.

[69] Ryan White and David Forsyth. 2006. Retexturing single views using texture and shading. In European Conference on Computer Vision. Springer, 70–81.

[70] Huisi Wu, Xiaomeng Lyu, and Zhenkun Wen. 2018. Automatic texture exemplar extraction based on global and local textureness measures. Computational Visual Media 4, 2 (2018), 173–184.

[71] Huisi Wu, Wei Yan, Ping Li, and Zhenkun Wen. 2020. Deep texture exemplar extraction based on trimmed T-CNN. IEEE Transactions on Multimedia 23 (2020), 4502–4514.

[72] Hu Ye, Jun Zhang, Sibo Liu, Xiao Han, and Wei Yang. 2023. Ip-adapter: Text compatible image prompt adapter for text-to-image diffusion models. arXiv preprint arXiv:2308.06721 (2023).

[73] Jianglei Ye, Yigang Wang, Fengmao Xie, Qin Wang, Xiaoling Gu, and Zizhao Wu. 2025. Slot-VTON: subject-driven diffusion-based virtual try-on with slot attention. The Visual Computer 41, 5 (2025), 3297–3308.

[74] Yu-Ying Yeh, Jia-Bin Huang, Changil Kim, Lei Xiao, Thu Nguyen-Phuoc, Numair Khan, Cheng Zhang, Manmohan Chandraker, Carl S Marshall, Zhao Dong, et al. 2024. Texturedreamer: Image-guided texture synthesis through geometry-aware diffusion. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 4304–4314.

[75] Yunchen Yu, Bruce Walter, Steve Marschner, and Andrea Weidlich. 2025. Realistic Cloth Rendering with a Ray-Wave Hybrid Shading Model. ACM Transactions on Graphics (TOG) 44, 6 (2025), 1–17.

[76] Jianhao Zeng, Dan Song, Weizhi Nie, Hongshuo Tian, Tongtong Wang, and An-An Liu. 2024c. Cat-dm: Controllable accelerated virtual try-on with diffusion model. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. 8372–8382.

[77] Xianfang Zeng, Xin Chen, Zhongqi Qi, Wen Liu, Zibo Zhao, Zhibin Wang, Bin Fu, Yong Liu, and Gang Yu. 2024a. Paint3d: Paint anything 3d with lighting-less texture diffusion models. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. 4252–4262.

[78] Zheng Zeng, Valentin Deschaintre, Iliyan Georgiev, Yannick Hold-Geoffroy, Yiwei Hu, Fujun Luan, Ling-Qi Yan, and Miloš Hašan. 2024b. RGB↔X: Image decomposition and synthesis using material-and lighting-aware diffusion models. In ACM SIGGRAPH 2024 Conference Papers. Article 75, 11 pages.

[79] Youyi Zhan, Tuanfeng Y Wang, Tianjia Shao, and Kun Zhou. 2024. Pattern guided uv recovery for realistic video garment texturing. IEEE Transactions on Visualization and Computer Graphics 30, 12 (2024), 7531–7543.

[80] Cheng Zhang, Yuanhao Wang, Francisco Vicente, Chenglei Wu, Jinlong Yang, Thabo Beeler, and Fernando Dela Torre. 2024. FabricDiffusion: High-fidelity texture transfer for 3d garments generation from in-the-wild images. In SIGGRAPH Asia 2024 Conference Papers. 1–12.

[81] Lvmin Zhang, Anyi Rao, and Maneesh Agrawala. 2023. Adding conditional control to text-to-image diffusion models. In Proceedings of the IEEE/CVF International Conference on Computer Vision. 3836–3847.

[82] Richard Zhang, Phillip Isola, Alexei A Efros, Eli Shechtman, and Oliver Wang. 2018. The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. In CVPR. 586–595.

[83] Zechuan Zhang, Ji Xie, Yu Lu, Zongxin Yang, and Yi Yang. 2025. In-contextedit: Enabling instructional image editing with in-context generation in large scale diffusion transformer. arXiv preprint arXiv:2504.20690 (2025).

[84] Xilong Zhou, Milos Hasan, Valentin Deschaintre, Paul Guerrero, Kalyan Sunkavalli, and Nima Khademi Kalantari. 2022. Tilegen: Tileable, controllable material generation and capture. In SIGGRAPH Asia 2022 conference papers. 1–9.

[85] Luyang Zhu, Yingwei Li, Nan Liu, Hao Peng, Dawei Yang, and Ira Kemelmacher-Shlizerman. 2024. M&mvto: Multi-garment virtual try-on and editing. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 1346–1356.
