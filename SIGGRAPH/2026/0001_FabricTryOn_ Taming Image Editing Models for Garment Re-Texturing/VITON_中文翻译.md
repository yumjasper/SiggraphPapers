# VITON：一个基于图像的虚拟试衣网络

**Xintong Han, Zuxuan Wu, Zhe Wu, Ruichi Yu, Larry S. Davis**
马里兰大学帕克分校
{xintong, zxwu, zhewu, richyu, lsd}@umiacs.umd.edu

> 原文标题：VITON: An Image-based Virtual Try-on Network
> 模型与代码：https://github.com/xthan/VITON
> 说明：本文为原文完整中文译本，章节、公式与图表编号与原文一一对应；参考文献条目保留英文原貌。

## 摘要

我们提出了一个基于图像的虚拟试衣网络（VITON），它在任何形式下都不使用 3D 信息，而是采用由粗到细的策略，将一件期望的服装无缝地迁移到人的对应区域上。以一个全新的、与服装无关（clothing-agnostic）却具备描述能力的人体表示作为条件，我们的框架首先生成一张粗合成图像，其中目标服装被套在同一个人身上，并保持与其原图相同的姿态。随后，我们用一个精细化网络来增强初始阶段模糊的服装区域。该网络被训练来学习应该从目标服装中利用多少细节，以及应该把这些细节施加到人身上的哪个位置，从而合成出一张目标服装自然形变、视觉图案清晰的照片级真实（photo-realistic）图像。在我们新收集的数据集上的实验表明，该方法在基于图像的虚拟试衣任务上优于当前最先进的生成模型。

## 1. 引言

近年来，时尚单品的在线购物需求持续增长。美国在线服装与配饰的销售额预计将从 2016 年的 720 亿美元增长到 2022 年的 1230 亿美元 [1]。尽管在线时尚购物提供了便利，但消费者在网上购买服装时，仍然担心商品图片中的某件时尚单品穿在自己身上会是什么样子。因此，让消费者能够虚拟试穿衣服，不仅能提升购物体验、改变人们购买服装的方式，还能为零售商节省成本。受此驱动，TriMirror、Fits Me 等多家公司开发了各种虚拟试衣间/试衣镜。然而，这些系统背后的关键使能因素是对人体体形的 3D 测量，这些测量或者由深度相机直接采集 [40]，或者利用训练数据从 2D 图像中推断得到 [4, 45]。尽管这些 3D 建模技术能够在人身上实现逼真的服装仿真，但安装硬件的成本与采集 3D 标注数据的成本，阻碍了它们的大规模部署。

我们提出一种基于图像的虚拟试衣方法，它仅依赖普通的 RGB 图像，不利用任何 3D 信息。我们的目标是：通过将一张商品图像无缝地叠加到已穿衣者的对应区域上，合成一张照片级真实的新图像（如图 1 所示）。合成图像应当在感知上令人信服，并满足以下三点要求：

1. 人的身体部件与姿态与原图保持一致；
2. 商品图像中的服装单品以人的姿态与体形为条件，发生自然的形变；
3. 目标商品细节层面的视觉图案清晰可见，这不仅包括颜色、纹理这类低层特征，也包括刺绣、logo 这类复杂的图形。

服装具有非刚性（non-rigid）的本质，经常发生形变与遮挡，这为同时满足上述要求带来了显著挑战，在没有 3D 信息的情况下尤其如此。

![图 1](images/fig1.png)

图 1：我们方法生成的虚拟试衣结果。每一行展示同一个人虚拟试穿不同的服装单品。我们的模型将单品自然地渲染到人身上，同时保持她的姿态，并保留目标服装单品的细节特征。

条件生成对抗网络（conditional GANs）在图像生成 [37, 26]、图像到图像翻译 [20] 以及编辑任务 [49] 上已经展示了令人印象深刻的结果，看上去是解决该问题的一种自然途径。具体来说，它们以某个输入信号为条件，最小化对抗损失，使得生成器产生的样本在判别器看来与真实样本无法区分 [37, 33, 20, 32]。然而，它们只能粗略地变换诸如物体类别与属性之类的信息，无法生成图形细节，也难以适应几何变化 [50]。这限制了它们在虚拟试衣这类任务上的能力，因为这类任务要求生成的样本中具备目标服装单品的视觉细节与真实形变。

为解决这些局限，我们提出了虚拟试衣网络（VITON），一个由粗到细的框架，它将商品图像中的目标服装单品无缝地迁移到 2D 图像中已穿衣者的对应区域。图 2 给出了 VITON 的概览。具体而言，我们首先引入一种服装无关的人体表示，它由一组全面的特征构成，用于描述一个人的不同侧面。以该表示为条件，我们采用一个多任务编码器-解码器网络生成一张粗糙的合成穿衣人物图像（保持相同姿态、穿着目标服装），同时生成对应的服装区域掩码。该掩码随后被用来作为引导，对目标服装单品进行形变（warp）。此外，我们使用一个精细化网络，它被训练来学习如何把形变后的服装单品合成到粗合成图像上，从而在自然的形变与细节视觉图案下完成目标单品的迁移。为验证我们的方法，我们在新收集的数据集上进行了用户研究，结果表明 VITON 生成的虚拟试衣结果更加真实、更具吸引力，优于当前最先进的方法。

## 2. 相关工作

**时尚分析。** 由于巨大的盈利潜力，时尚分析领域已有大量研究。多数现有方法聚焦于服装解析 [44, 28]、按属性进行服装识别 [31]、把街拍中的服装匹配到在线商品 [30, 14]、时尚推荐 [19]、视觉搭配性学习 [43, 16]，以及时尚趋势预测 [2]。与这些工作相比，我们关注仅以 2D 图像为输入的虚拟试衣。与近期那些只修改服装属性（例如颜色与纹理）的交互式检索工作 [25, 48, 15] 相比，我们的任务更具挑战，因为虚拟试衣要求尽可能保留目标服装图像的细节，包括完全相同的款式、刺绣、logo、文字等。

**图像合成。** GAN [12] 是图像合成中最流行的深度生成模型之一，在图像生成 [8, 36] 与图像编辑 [49, 34] 等任务上展现了良好结果。为了在生成样本中引入期望的性征，研究者还使用不同形式的信号作为条件先验，例如类别标签 [33]、文本 [37]、属性 [41] 等。近期有少量研究利用条件 GAN 探讨图像到图像翻译问题 [20]，即把给定的输入图像变换为另一种表示的图像，例如由对应的边缘图、语义标签图生成 RGB 图像，或反向进行。近期 Chen 与 Koltun [6] 使用回归损失训练 CNN 来完成该任务，而不使用对抗训练。这些方法能够产生照片级真实的图像，但在发生几何变化时效果有限 [50]。作为替代，我们提出了一个关注服装区域、处理服装形变的精细化网络，用于虚拟试衣。

在面向时尚应用的图像合成方面，Yoo 等人 [46] 以商品图像为条件生成穿衣人物（或反向），但不考虑人的姿态。Lassner 等人 [26] 描述了一个穿着服装的人物生成模型，但尚不清楚如何控制生成结果中的时尚单品。更相关的工作是 FashionGAN [51]，它把人物身上的时尚单品按要求文本描述替换为新的单品。与之相对，我们感兴趣的是将参考图像中的服装单品精确地替换为目标单品，并用一个新颖的由粗到细框架来解决该问题。

**虚拟试衣。** 虚拟试衣在计算机图形学领域已有大量工作。Guan 等人提出 DRAPE [13]，在不同体型与姿态的 3D 人体上仿真 2D 服装设计。Hilsmann 与 P. Eisert [18] 基于运动模型对服装动态地重新赋纹理，用于虚拟试衣镜环境中的实时可视化。Sekine 等人 [40] 提出一个虚拟试衣系统，通过深度图像推断用户体形，从而把 2D 服装图像调整到用户身上。近期，Pons-Moll 等人 [35] 使用穿衣人体的多部件 3D 模型进行服装捕捉与重定向。Yang 等人 [45] 从单视图 2D 图像恢复服装的 3D 网格，并进一步重定向到其他人体上。与依赖 3D 测量来精确仿真服装不同，我们的工作关注直接从 2D 图像合成感知上正确的照片级真实图像，计算上更高效。在计算机视觉领域，探索虚拟试衣任务的工作尚不多。近期 Jetchev 与 Bergmann [21] 提出条件类比 GAN 来交换时尚单品。然而在测试时，他们需要目标单品与人物身上原有单品两者的商品图像，这在实际场景中不可行。此外，由于没有注入任何人体表示，也没有显式考虑形变，该方法无法生成照片级真实的虚拟试衣结果。

![图 2](images/fig2.png)

图 2：VITON 的整体概览。VITON 包含两个阶段：(a) 编码器-解码器生成器阶段（第 3.2 节）；(b) 精细化阶段（第 3.3 节）。

## 3. VITON

VITON 的目标是：给定一张包含穿衣人物的参考图像 I 与一件目标服装单品 c，合成一张新图像 Î，其中 c 被自然地迁移到同一个人的对应区域上，同时保留该人的身体部件与姿态信息。高质量合成的关键在于学习一个从商品图像到身体上服装的恰当变换。一种直接的做法是利用"姿态固定的人穿着不同衣服"的训练数据及其对应商品图像，但这类数据通常难以获取。

在实际的虚拟试衣场景中，测试时只有一张参考图像和一张期望的商品图像可用。因此我们在训练时采用相同的设定：给定一张人穿着 c 的参考图像 I 以及 c 的商品图像作为输入（下文中我们用 c 指代单品 c 的商品图像）。于是问题变为：给定商品图像 c 与人的信息，如何学习一个生成器，使其不仅在训练时能重建 I，更重要的是在测试时能够泛化——用任意期望的服装单品合成出感知上令人信服的图像。

为此，我们首先引入一种服装无关的人体表示（第 3.1 节）。然后以该人体表示与目标服装图像为条件，用编码器-解码器架构合成参考图像（第 3.2 节）。所得粗结果再经由精细化网络进一步改善，以呈现细节视觉图案与形变（第 3.3 节）。整体框架如图 2 所示。

![图 3](images/fig3.png)

图 3：服装无关的人体表示。给定参考图像 I，我们提取该人的姿态、体形以及脸部和头发区域，并将这些信息作为生成器部分输入。

### 3.1 人体表示

虚拟试衣合成的一个主要技术挑战是：把目标服装图像形变到贴合人的姿态。为此，我们引入一种服装无关的人体表示，它包含一组特征（图 3），包括姿态、身体部件、脸和头发，作为先验来约束合成过程。

**姿态热力图（Pose heatmap）。** 人体姿态的变化会导致服装不同的形变，因此我们用当前最先进的姿态估计器 [5] 显式地建模姿态信息。计算得到的人体姿态表示为 18 个关键点的坐标。为了利用它们的空间布局，每个关键点被进一步变换为一张热力图：以关键点为中心、`11 × 11` 的邻域内填 1，其余位置填 0。所有关键点的热力图被堆叠成一个 18 通道的姿态热力图。

**人体表示（Human body representation）。** 服装的外观高度依赖体形，因此如何迁移目标时尚单品取决于不同身体部件（例如手臂或躯干）的位置与体形。为此，我们用当前最先进的人体解析器 [11] 计算一张人体分割图，其中不同区域代表手臂、腿等不同身体部件。我们进一步把分割图转换为 1 通道的二值掩码，其中 1 表示人体（脸和头发除外），其余为 0。这张直接从 I 导出的二值掩码会被降采样到较低分辨率（如图 3 所示的 `16 × 12`），以避免体形与目标服装冲突时产生的伪影，这与 [51] 中的做法一致。

**脸和头发分割（Face and hair segment）。** 为了保持人物身份，我们引入了脸部、肤色、发型等物理属性。我们使用人体解析器 [11] 提取人物脸部和头发区域的 RGB 通道，在生成新图像时注入身份信息。

最后，我们把这三张特征图调整到相同分辨率并拼接，构成服装无关的人体表示 p，使得 p ∈ R^{m×n×k}，其中 m = 256、n = 192 为特征图的高与宽，k = 18 + 1 + 3 = 22 表示通道数。该表示包含了关于人的丰富信息，在其上执行卷积以建模这些信息之间的关系。注意我们的表示比先前工作 [32, 51] 更为细致。

### 3.2 多任务编码器-解码器生成器

给定服装无关的人体表示 p 与目标服装图像 c，我们提出通过重建的方式来合成参考图像 I，从而学习从 c 到 p 对应区域的自然迁移。具体来说，我们使用一个多任务编码器-解码器框架，同时生成穿衣人物图像以及该人物的服装掩码。除了引导网络关注服装区域之外，预测得到的服装掩码还会被进一步用于精细化生成结果，这将在第 3.3 节讨论。该编码器-解码器是带跳跃连接的通用 U-Net 架构 [38]，跳跃连接通过旁路在层与层之间直接共享信息。

形式化地，设 G_C 为编码器-解码器生成器所近似的函数。它以拼接后的 c 与 p 为输入，产生一个 4 通道输出 (I′, M) = G_C(c, p)，其中前 3 个通道表示合成图像 I′，最后一个通道 M 表示服装区域的分割掩码，如图 2 上方所示。我们希望学到一个生成器，使 I′ 接近参考图像 I，且 M 接近 M₀（M₀ 是人体解析器在 I 上预测的伪真值服装掩码）。实现这一点的简单方法是用 L1 损失训练网络，当目标像 M₀ 这样是二值掩码时，它能产生不错的结果。然而当期望输出是一张彩色图像时，L1 损失倾向于产生模糊图像 [20]。参照 [22, 27, 7]，我们使用感知损失，它度量合成图像与真值图像在视觉感知网络对应特征图之间的距离。于是编码器-解码器的损失函数可写为感知损失与 L1 损失之和：

L_{G_C} = Σ_{i=0}^{5} λ_i ||φ_i(I′) − φ_i(I)||₁ + ||M − M₀||₁,   (1)

其中第一项中的 φ_i(y) 是图像 y 在视觉感知网络 φ 中第 i 层的特征图，φ 是在 ImageNet 上预训练的 VGG19 [42] 网络。对于 i ≥ 1 的层，我们使用 VGG 模型的 'conv1_2'、'conv2_2'、'conv3_2'、'conv4_2'、'conv5_2'；对于第 0 层，我们直接使用 RGB 像素值。超参数 λ_i 控制第 i 层对总损失的贡献。感知损失迫使合成图像在 RGB 值上匹配真值图像，同时也匹配它们在一个视觉感知模型不同层的激活，从而使合成网络学到逼真的图案。式 1 的第二项是一个回归损失，促使预测的服装掩码 M 与 M₀ 相同。

通过最小化式 1，编码器-解码器学到如何以人体表示为条件迁移目标服装。虽然合成的穿衣人物与原始图像中的姿态、身体部件和身份相符（如图 5 第三列所示），但目标单品的细节，例如文字、logo 等，是缺失的。这或许可归因于当前最先进生成器对合成过程控制能力的局限：它们通常被优化为合成整体上看起来与真值图像相似的图像，而并不知道在何处以及如何生成细节。为解决该问题，VITON 使用一个精细化网络，连同预测得到的服装掩码 M，一起改善粗结果 I′。

![图 4](images/fig4.png)

图 4：对服装图像做形变。给定目标服装图像与第一阶段预测的服装掩码，我们用形状上下文匹配估计 TPS 变换，生成形变后的服装图像。

### 3.3 精细化网络

VITON 中的精细化网络 G_R 被训练来利用形变后目标单品的逼真细节，渲染粗结果中的模糊区域。

**形变后的服装单品。** 我们直接从目标服装图像 c 中借用信息，以填补粗样本生成区域中的细节。然而，由于衣服会以人的姿态和体形为条件发生形变，直接粘贴商品图像并不合适。因此，我们通过形状上下文匹配 [3] 估计薄板样条（TPS, thin plate spline）变换，对服装单品做形变，如图 4 所示。更具体地说，我们提取 c 的前景掩码，并计算该掩码与由式 1 估计得到的人物服装掩码 M 之间的 shape context TPS warps [3]。计算得到的 TPS 参数随后被用于把目标服装图像 c 变换为形变版本 c′。于是，形变后的服装图像与人的姿态和体形信息相符，并完整保留了目标单品的细节。这一思路类似于近期用于人脸合成的 2D/3D 纹理形变方法 [52, 17]，它们利用 2D 人脸关键点和 3D 姿态估计来做形变。与之不同的是，由于缺少服装单品的精确标注，我们依赖基于形状上下文的形变。注意，用形状上下文匹配估计 TPS 的一个潜在替代方案是像 [23] 那样通过孪生网络学习 TPS 参数；但对于非刚性衣服而言这尤其困难，我们的经验发现，直接使用 context shape matching 在虚拟试衣中能得到更好的形变结果。

**学习合成（Learn to composite）。** 把形变后的服装单品 c′ 合成到粗合成图像 I′ 上，期望既能将 c′ 与服装区域无缝结合，又能恰当地处理手臂或头发位于身体前方的遮挡情况。因此，我们通过一个精细化网络来学习如何进行合成。如图 2 下方所示，我们先把 c′ 与粗输出 I′ 拼接，作为精细化网络 G_R 的输入。精细化网络随后生成 1 通道的合成掩码 α ∈ (0, 1)^{m×n}，指示从两个来源（形变后的服装单品 c′ 与粗图像 I′）各利用多少信息。VITON 的最终虚拟试衣输出 Î 是 c′ 与 I′ 的合成：

Î = α ⊙ c′ + (1 − α) ⊙ I′,   (2)

其中 ⊙ 表示逐元素矩阵乘法。为学到最优的合成掩码，我们用与式 1 相似的感知损失 L_perc 最小化生成结果 Î 与参考图像 I 之间的差异：

L_perc(Î, I) = Σ_{i=3}^{5} λ_i ||φ_i(Î) − φ_i(I)||₁,   (3)

其中 φ 表示视觉感知网络 VGG19。此处我们只使用 'conv3_2'、'conv4_2'、'conv5_2' 计算该损失。由于视觉感知网络的较低层更关注图像的像素级细节而非其内容 [10]，I 与 Î 之间的微小位移（通常由不完美的形变引起）会导致较低层（'conv1' 与 'conv2'）的特征图之间出现很大失配——不过在虚拟试衣设定中这是可接受的。因此，仅使用较高层，我们鼓励模型忽略不完美形变的影响，从而能够选择形变后的目标服装图像并保留更多细节。

我们进一步用 L1 范数和全变分（TV）范数对 G_R 生成的合成掩码输出做正则化。精细化网络的完整目标函数于是变为：

L_{G_R} = L_perc(Î, I) − λ_warp ||α||₁ + λ_TV ||∇α||₁,   (4)

其中 λ_warp 与 λ_TV 分别表示 L1 范数和 TV 范数的权重。最小化负的 L1 项促使模型从形变后的服装图像中利用更多信息、渲染更多细节。全变分正则项 ||∇α||₁ 惩罚生成合成掩码 α 的梯度，使其在空间上平滑，从而让从形变区域到粗结果的过渡看起来更自然。

图 5 可视化展示了我们方法不同步骤生成的结果。给定目标服装单品与人的表示，编码器-解码器产生一张粗结果，其中人的姿态、体形和脸部得以保留，但目标服装单品上的图形和纹理等细节是缺失的。基于服装掩码，我们的精细化阶段对目标服装图像做形变，并预测一张合成掩码来确定粗合成图像中哪些区域应当被替换。相应地，从目标服装图像"复制"来的重要细节（第 1 个例子中的材质、第 2 个例子中的文字、第 3 个例子中的图案）被"粘贴"到人物的对应服装区域上。

![图 5](images/fig5.png)

图 5：我们方法各步骤的输出。由编码器-解码器生成的粗合成结果，通过学习合成掩码进一步改善，以呈现细节和形变。

## 4. 实验

### 4.1 数据集

[21] 中使用的数据集是开展虚拟试衣实验的良好选择，但它并未公开。因此我们收集了一个类似的数据集。我们首先爬取了约 19,000 对正面视角女性和上衣服装的图像对，然后移除没有解析结果的噪声图像，得到 16,253 对。剩余图像进一步划分为训练集和测试集，分别包含 14,221 对和 2,032 对。注意在测试时，人物应当穿着与目标服装不同的单品，以符合真实场景，因此我们随机打乱了这 2,032 个测试对中的服装商品图像用于评估。

> 脚注 2：我们聚焦上衣，是因为它在服饰中具有代表性，具备多样的视觉图形和显著的形变。我们的方法具有通用性，也可以针对裤子、裙子、外套等训练。

### 4.2 实现细节

**训练设置。** 参照近期使用编码器-解码器结构的工作 [21, 36]，我们使用 Adam [24] 优化器，β₁ = 0.5、β₂ = 0.999，学习率固定为 0.0002。编码器-解码器生成器训练 15K 步，精细化网络训练 6K 步，批大小均为 16。合成样本的分辨率为 `256 × 192`。

**编码器-解码器生成器。** 我们用于粗阶段的网络在编码和解码部分各包含 6 个卷积层。所有编码层使用 `4 × 4` 空间滤波器、步长为 2，滤波器数量分别为 64、128、256、512、512、512。解码部分采用类似的 `4 × 4` 空间滤波器，所有层步长为 1/2，通道数分别为 512、512、256、128、64、4。激活函数与批归一化的选择与 [20] 相同。编码器与解码器之间加入跳跃连接 [38] 以提升性能。式 1 中的 λ_i 用于恰当地缩放各项损失 [6]。

**精细化网络。** 该网络是一个四层全卷积模型。前三层各使用 `3 × 3 × 64` 滤波器，后接 Leaky ReLU；最后一层用 `1 × 1` 空间滤波器输出合成掩码，后接 sigmoid 激活函数把输出缩放到 (0, 1) 区间。式 4 中的 λ_i 与式 1 相同，λ_warp = 0.1，λ_TV = 5e−6。

**运行时间。** VITON 各组成部分的运行时间为：人体解析 159ms、姿态估计 220ms、编码器-解码器 27ms、TPS 180ms、精细化 20ms。除 TPS 外的结果均在 K40 GPU 上测得。我们预期 TPS 在 GPU 上实现后能进一步加速。

### 4.3 对比方法

为验证我们框架的有效性，我们与以下替代方法进行比较。

**带人体表示的 GAN（PRGAN）[32, 51]。** 现有以姿态 [32] 或体形信息 [51] 为条件的 GAN 方法无法直接比较，因为它们并非为虚拟试衣任务而设计。为做公平比较，我们把 [51, 32] 的输入扩充为与我们模型相同（22 通道表示 p + 目标服装图像 c），并采用它们的 GAN 结构来合成参考图像。

**条件类比 GAN（CAGAN）[21]。** CAGAN 把虚拟试衣任务表述为一个图像类比问题——训练 Cycle-GAN [50] 时把原有单品与目标服装单品一同作为条件。然而在测试时，它同样需要参考图像中原有服装的商品图像，这在实际场景中不可行。为完整性起见我们仍与该方做比较。注意为公平起见，我们修改其编码器-解码器生成器使其结构与我们相同，从而也能生成 `256 × 192` 的图像。其他实现细节与 [21] 相同。

**级联精细化网络（CRN）[6]。** CRN 利用一系列级联的精细化模块，每个模块接收上一模块的输出以及输入的下采样版本，生成高分辨率合成图像。在不使用对抗训练的情况下，CRN 用 CNN 回归到目标图像。与 CRN 比较时，我们把与生成器相同的输入喂给 CRN，输出 `256 × 192` 的合成图像。

**编码器-解码器生成器。** 我们只用第一阶段的网络生成目标虚拟试衣效果，不使用 TPS 形变和精细化网络。

**非参数化形变合成。** 不使用编码器-解码器生成的粗输出，而是用形状上下文匹配估计 TPS 变换，并把形变后的服装粘贴到参考图像上。[51] 中也给出了类似的基线。

前三种最先进方法直接与我们的编码器-解码器生成器比较（均不显式地通过形变建模形变），而最后一种非参数化形变合成方法用于说明在粗结果基础上学习合成的重要性。

### 4.4 定性结果

图 6 展示了不同方法的视觉对比。CRN 和编码器-解码器产生模糊、粗糙的结果，因为它们不知道该在何处以及如何渲染目标服装单品的细节。使用对抗训练的方法产生了更锐利的边缘，但也带来了不希望的伪影。我们的非参数化基线与目标图像形变后的结果直接粘贴到人身上，而不考虑原有服装与目标服装之间的不一致，导致图像不自然。与这些方法相比，VITON 准确且无缝地生成细节丰富的虚拟试衣结果，印证了我们框架的有效性。

![图 6](images/fig6.png)

图 6：不同方法的定性比较。我们的方法有效地把目标服装渲染到人身上。

然而，最后一行在领口附近存在一些伪影，其原因在于我们的模型无法判断颈部附近哪些区域应当是可见的（例如领标在最终结果中应被隐藏，更多讨论见补充材料）。此外，在不提供任何商品图像的情况下，裤子也由我们的模型生成。这表明我们的模型隐式地学到了不同时尚单品之间的共现关系。若以处理脸和头发类似的方式处理裤子区域（即提取裤子区域并作为编码器输入），VITON 也能保持原有裤子。

![图 7](images/fig7.png)

图 7：从人体表示中移除姿态与体形后的效果。对每种方法，我们展示其粗结果以及对应的编码器-解码器生成器输出的预测服装掩码。

**人体表示分析。** 为探究人体表示中姿态与体形的作用，我们分别把它们从表示中移除，并与完整表示做比较。采样得到的粗结果如图 7 所示。可以看到，对于姿态复杂的人，仅使用体形信息不足以处理遮挡与姿态歧义。体形信息对于把目标单品调整为正确尺寸同样至关重要。这证实了所提出的服装无关表示确实比先前工作更全面、更有效。

**失败案例。** 图 8 展示了我们方法的两个失败案例，其原因分别是罕见姿态（左侧例子）或当前服装与目标服装形状的巨大不匹配（右侧例子中的右臂）。

![图 8](images/fig8.png)

图 8：我们方法的失败案例。

**野外结果。** 除在受约束图像上实验外，我们还使用了 COCO 数据集 [29] 中的野外图像，裁剪出人体区域后在其上运行我们的方法。样例结果见图 9，这表明我们的方法在诸如生成穿衣人物 [26] 这类应用中具有潜力。

![图 9](images/fig9.png)

图 9：野外结果。我们的方法被应用于 COCO 中的图像。

### 4.5 定量结果

我们还基于 Inception Score [39] 与用户研究，定量比较 VITON 与替代方法。

**Inception Score。** Inception Score（IS）[39] 常用于定量评估图像生成模型的合成质量 [32, 33, 47]。生成视觉多样且语义有意义图像的模型会有更高的 Inception Score，该指标在 CIFAR10 等图像数据集上与人类评价相关性良好。

**感知用户研究。** 尽管 Inception Score 可以作为图像合成质量的指标，但它无法反映目标服装的细节是否被自然地迁移，也无法反映合成图像中穿衣人物的姿态与身体是否被保留。因此，与 [6, 9] 类似，我们在 Amazon Mechanical Turk（AMT）平台上开展了用户研究。每次试验中，工作人员会看到一张人物图像、一张目标服装图像，以及由两种不同方法生成的两个虚拟试衣结果（均为 256×192）。工作人员被要求选择在虚拟试衣情境下更真实、更准确的那一个。每个 AMT 任务包含 5 次这样的试验，时限 200 秒。参照 [6]，我们采用某方法被评为优于其他方法的试验百分比作为人类评价指标（随机水平为 50%）。

定量比较汇总于表 1。注意人类评分评估的是虚拟试衣结果（即穿着目标单品的人物合成图像）是否真实。然而我们并没有这样的真值图像——同一个人在同一姿态下穿着目标单品（IS 度量的是集合的特性，因此我们用测试集中的所有参考图像来估计真实数据的 IS）。

| 方法 | IS | Human |
| --- | --- | --- |
| PRGAN [32, 51] | 2.688 ± 0.098 | 27.3% |
| CAGAN [21] | 2.981 ± 0.087 | 21.8% |
| CRN [6] | 2.449 ± 0.070 | 69.1% |
| Encoder-Decoder | 2.455 ± 0.110 | 58.4% |
| Non-parametric | 3.373 ± 0.142 | 46.4% |
| VITON (Ours) | 2.514 ± 0.130 | 77.2% |
| Real Data | 3.312 ± 0.098 | - |

![表 1](images/table1.png)

表 1：在我们虚拟试衣数据集上的定量评估。

根据该表，我们得出以下观察：(a) 诸如 Inception Score 的自动指标不适合评估虚拟试衣这类任务。原因有两方面：第一，这些指标倾向于奖励由对抗训练或直接图像粘贴生成的更锐利的图像内容，因为它们在 Inception 模型中具有比平滑图像更高的神经元激活值。这甚至导致非参数化基线比真实图像的 IS 更高。第二，它们不了解任务，无法度量虚拟试衣系统所期望具备的特性。例如 CRN 的 IS 最低，但在用户研究中排名第二。[27, 6] 中也观察到类似现象。(b) 由人体表示引导的方法（PRGAN、CRN、编码器-解码器、VITON）更受人类青睐。CAGAN 与非参数化方法直接以原始人物图像为输入，因此无法处理原有服装与目标服装不一致的情况，例如在人穿着长袖衬衫时渲染一件短袖 T 恤。(c) 通过把粗结果与形变后的服装图像合成，VITON 的表现优于各个单独组件。VITON 也获得了高于最先进生成模型的人类评价分数，并输出更照片级真实的虚拟试衣效果。

为更好地理解该研究的噪声，我们参照 [6, 32] 在 AMT 上进行了限时（0.25s）的真假判断测试，结果显示 17.18% 的生成图像被评为真实，11.46% 的真实图像被评为生成。

## 5. 结论

我们提出了虚拟试衣网络（VITON），它能够仅依赖 RGB 图像把商品图像中的服装单品迁移到人身上。首先以详细的服装无关人体表示为条件，用多任务编码器-解码器生成一个粗样本；粗结果再经由一个学习最优合成方式的精细化网络得到增强。我们在新收集的数据集上进行了实验，在定量与定性两方面都取得了有前景的结果。这表明我们基于 2D 图像的合成流程可以作为昂贵 3D 方法的替代方案。

## 参考文献

[1] U.S. fashion and accessories e-retail revenue 2016-2022. https://www.statista.com/statistics/278890/us-apparel-and-accessories-retail-e-commerce-revenue/.

[2] Z. Al-Halah, R. Stiefelhagen, and K. Grauman. Fashion forward: Forecasting visual style in fashion. In ICCV, 2017.

[3] S. Belongie, J. Malik, and J. Puzicha. Shape matching and object recognition using shape contexts. IEEE TPAMI, 2002.

[4] F. Bogo, A. Kanazawa, C. Lassner, P. Gehler, J. Romero, and M. J. Black. Keep it smpl: Automatic estimation of 3d human pose and shape from a single image. In ECCV, 2016.

[5] Z. Cao, T. Simon, S.-E. Wei, and Y. Sheikh. Realtime multi-person 2d pose estimation using part affinity fields. In CVPR, 2017.

[6] Q. Chen and V. Koltun. Photographic image synthesis with cascaded refinement networks. In ICCV, 2017.

[7] A. Dosovitskiy and T. Brox. Generating images with perceptual similarity metrics based on deep networks. In NIPS, 2016.

[8] A. Dosovitskiy, J. Tobias Springenberg, and T. Brox. Learning to generate chairs with convolutional neural networks. In CVPR, 2015.

[9] C. Gan, Z. Gan, X. He, J. Gao, and L. Deng. Stylenet: Generating attractive visual captions with styles. In CVPR, 2017.

[10] L. A. Gatys, A. S. Ecker, and M. Bethge. Image style transfer using convolutional neural networks. In CVPR, 2016.

[11] K. Gong, X. Liang, X. Shen, and L. Lin. Look into person: Self-supervised structure-sensitive learning and a new benchmark for human parsing. In CVPR, 2017.

[12] I. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair, A. Courville, and Y. Bengio. Generative adversarial nets. In NIPS, 2014.

[13] P. Guan, L. Reiss, D. A. Hirshberg, A. Weiss, and M. J. Black. Drape: Dressing any person. ACM TOG, 2012.

[14] M. Hadi Kiapour, X. Han, S. Lazebnik, A. C. Berg, and T. L. Berg. Where to buy it: Matching street clothing photos in online shops. In ICCV, 2015.

[15] X. Han, Z. Wu, P. X. Huang, X. Zhang, M. Zhu, Y. Li, Y. Zhao, and L. S. Davis. Automatic spatially-aware fashion concept discovery. In ICCV, 2017.

[16] X. Han, Z. Wu, Y.-G. Jiang, and L. S. Davis. Learning fashion compatibility with bidirectional lstms. In ACM Multimedia, 2017.

[17] T. Hassner, S. Harel, E. Paz, and R. Enbar. Effective face frontalization in unconstrained images. In CVPR, 2015.

[18] A. Hilsmann and P. Eisert. Tracking and retexturing cloth for real-time virtual clothing applications. In MIRAGE, 2009.

[19] Y. Hu, X. Yi, and L. S. Davis. Collaborative fashion recommendation: a functional tensor factorization approach. In ACM Multimedia, 2015.

[20] P. Isola, J.-Y. Zhu, T. Zhou, and A. A. Efros. Image-to-image translation with conditional adversarial networks. In CVPR, 2017.

[21] N. Jetchev and U. Bergmann. The conditional analogy gan: Swapping fashion articles on people images. In ICCVW, 2017.

[22] J. Johnson, A. Alahi, and L. Fei-Fei. Perceptual losses for real-time style transfer and super-resolution. In ECCV, 2016.

[23] A. Kanazawa, D. W. Jacobs, and M. Chandraker. Warpnet: Weakly supervised matching for single-view reconstruction. In CVPR, 2016.

[24] D. Kingma and J. Ba. Adam: A method for stochastic optimization. arXiv preprint arXiv:1412.6980, 2014.

[25] A. Kovashka, D. Parikh, and K. Grauman. Whittlesearch: Image search with relative attribute feedback. In CVPR, 2012.

[26] C. Lassner, G. Pons-Moll, and P. V. Gehler. A generative model of people in clothing. In ICCV, 2017.

[27] C. Ledig, L. Theis, F. Huszár, J. Caballero, A. Cunningham, A. Acosta, A. Aitken, A. Tejani, J. Totz, Z. Wang, and W. Shi. Photo-realistic single image super-resolution using a generative adversarial network. In CVPR, 2017.

[28] X. Liang, L. Lin, W. Yang, P. Luo, J. Huang, and S. Yan. Clothes co-parsing via joint image segmentation and labeling with application to clothing retrieval. IEEE TMM, 2016.

[29] T.-Y. Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan, P. Dollár, and C. L. Zitnick. Microsoft coco: Common objects in context. In ECCV, 2014.

[30] S. Liu, Z. Song, G. Liu, C. Xu, H. Lu, and S. Yan. Street-to-shop: Cross-scenario clothing retrieval via parts alignment and auxiliary set. In CVPR, 2012.

[31] Z. Liu, P. Luo, S. Qiu, X. Wang, and X. Tang. Deepfashion: Powering robust clothes recognition and retrieval with rich annotations. In CVPR, 2016.

[32] L. Ma, X. Jia, Q. Sun, B. Schiele, T. Tuytelaars, and L. Van Gool. Pose guided person image generation. In NIPS, 2017.

[33] A. Odena, C. Olah, and J. Shlens. Conditional image synthesis with auxiliary classifier gans. In ICML, 2017.

[34] G. Perarnau, J. van de Weijer, B. Raducanu, and J. M. Álvarez. Invertible conditional gans for image editing. In NIPS Workshop, 2016.

[35] G. Pons-Moll, S. Pujades, S. Hu, and M. Black. Clothcap: Seamless 4d clothing capture and retargeting. ACM TOG, 2017.

[36] A. Radford, L. Metz, and S. Chintala. Unsupervised representation learning with deep convolutional generative adversarial networks. arXiv preprint arXiv:1511.06434, 2015.

[37] S. Reed, Z. Akata, X. Yan, L. Logeswaran, B. Schiele, and H. Lee. Generative adversarial text to image synthesis. In ICML, 2016.

[38] O. Ronneberger, P. Fischer, and T. Brox. U-net: Convolutional networks for biomedical image segmentation. In MICCAI, 2015.

[39] T. Salimans, I. Goodfellow, W. Zaremba, V. Cheung, A. Radford, and X. Chen. Improved techniques for training gans. In NIPS, 2016.

[40] M. Sekine, K. Sugita, F. Perbet, B. Stenger, and M. Nishiyama. Virtual fitting by single-shot body shape estimation. In 3D Body Scanning Technologies, 2014.

[41] W. Shen and R. Liu. Learning residual images for face attribute manipulation. CVPR, 2017.

[42] K. Simonyan and A. Zisserman. Very deep convolutional networks for large-scale image recognition. In ICLR, 2015.

[43] A. Veit, B. Kovacs, S. Bell, J. McAuley, K. Bala, and S. Belongie. Learning visual clothing style with heterogeneous dyadic co-occurrences. In CVPR, 2015.

[44] K. Yamaguchi, M. Hadi Kiapour, and T. L. Berg. Paper doll parsing: Retrieving similar styles to parse clothing items. In ICCV, 2013.

[45] S. Yang, T. Ambert, Z. Pan, K. Wang, L. Yu, T. Berg, and M. C. Lin. Detailed garment recovery from a single-view image. In ICCV, 2017.

[46] D. Yoo, N. Kim, S. Park, A. S. Paek, and I. S. Kweon. Pixel-level domain transfer. In ECCV, 2016.

[47] H. Zhang, T. Xu, H. Li, S. Zhang, X. Huang, X. Wang, and D. Metaxas. Stackgan: Text to photo-realistic image synthesis with stacked generative adversarial networks. In ICCV, 2017.

[48] B. Zhao, J. Feng, X. Wu, and S. Yan. Memory-augmented attribute manipulation networks for interactive fashion search. In CVPR, 2017.

[49] J.-Y. Zhu, P. Krähenbühl, E. Shechtman, and A. A. Efros. Generative visual manipulation on the natural image manifold. In ECCV, 2016.

[50] J.-Y. Zhu, T. Park, P. Isola, and A. A. Efros. Unpaired image-to-image translation using cycle-consistent adversarial networks. In ICCV, 2017.

[51] S. Zhu, S. Fidler, R. Urtasun, D. Lin, and C. L. Chen. Be your own prada: Fashion synthesis with structural coherence. In ICCV, 2017.

[52] X. Zhu, Z. Lei, J. Yan, D. Yi, and S. Z. Li. High-fidelity pose and expression normalization for face recognition in the wild. In CVPR, 2015.

---

# 补充材料

## 详细的网络结构

图 1 展示了编码器-解码器生成器的详细网络结构，图 2 展示了精细化网络的详细结构。

![图 1](images/sfig1.png)

图 1：编码器-解码器生成器的网络结构。蓝色方块表示编码层，绿色方块表示解码层。Convolution 表示步长为 2 的 `4 × 4` 卷积。Leaky ReLU 的负斜率为 0.2。Deconvolution 表示步长为 1/2 的 `4 × 4` 卷积。Dropout 概率设为 0.5。

![图 2](images/sfig2.png)

图 2：精细化网络的网络结构。Convolution 表示步长为 1 的 `3 × 3` 卷积。Leaky ReLU 的负斜率为 0.2。

## 人体表示分析

为探究人体表示中姿态与体形的作用，我们分别把它们从人体表示中移除，并训练相应的编码器-解码器生成器，与使用完整表示学到的生成器做比较（如同正文图 7）。此处我们给出更多的定性结果与分析。

**不含姿态的人体表示。** 图 3 展示了更多例子，说明忽略人物姿态表示会导致虚拟试衣结果不理想。尽管体形表示与脸/头发信息被保留，但未捕捉人物姿态的模型无法确定人的手臂与手应当出现在何处。例如图 3 中的第 1、3、5 个例子，在不建模姿态的情况下手几乎不可见。在第 2、4 个例子中，仅给定人物轮廓（体形），无姿态模型在生成虚拟试衣结果中的前臂时产生歧义，因为前臂可能位于身体前方或后方，也可能位于身体某一侧。注意在这些消融结果中，为简洁起见我们仅展示各模型的粗结果。

![图 3](images/sfig3.png)

图 3：使用我们的人体表示训练的编码器-解码器生成器，与使用不含姿态的表示训练的生成器，两者输出（粗结果 + 服装掩码）的比较。

**不含体形的人体表示。** 图 4 展示了体形对生成良好合成结果至关重要的情形，例如虚拟试穿加大码服装。有趣的是，我们还发现体形有助于保持人物姿态（第 2、5 个例子），这说明体形与姿态可以相互受益。

![图 4](images/sfig4.png)

图 4：使用我们的人体表示训练的编码器-解码器生成器，与使用不含体形的表示训练的生成器，两者输出（粗结果 + 服装掩码）的比较。

**定量评估。** 此外，我们开展了相同的用户研究，分别将我们的人体表示与不含体形、不含姿态的表示做比较。在 67.6% 的试验中我们的方法优于不含体形的表示，在 77.4% 的试验中优于不含姿态的表示。

## 更多定性结果

下面我们给出与替代方法的更多定性比较（图 5），以及我们完整方法的更多结果（图 6）。可以得出与正文相同的结论。

![图 5](images/sfig5.png)

图 5：VITON 与其他方法的比较。图中编号与正文一致。

![图 6](images/sfig6.png)

图 6：VITON 的虚拟试衣结果。每一行是同一个人虚拟试穿不同的目标服装单品。

## 颈部附近的伪影

正如正文所述，在合成图像中可能会在颈部区域附近观察到一些伪影。这缘于在形变阶段（见正文图 4），我们的模型把整个服装前景区域作为精细化网络的输入进行形变，而诸如领标和内衣领这类区域由于遮挡应当在精细化结果中被忽略。

消除这些伪影的一种方法是训练一个分割模型 [2]，在形变前把这些区域去掉。我们在训练数据集中为 2,000 张图像标注了这些区域，以此训练一个简单的 FCN 模型 [2] 用于该目的。测试时，将该分割模型应用于目标服装图像，去掉在精细化结果中不应可见的颈部区域。这样我们就能摆脱上述伪影。部分示例如图 7 所示。注意在正文中，为与替代方法做公平比较，结果是在不使用该分割预处理步骤的情况下得到的。

![图 7](images/sfig7.png)

图 7：我们训练一个 FCN 模型，在测试时分割并移除会导致伪影的区域。这些示例中的原始结果也包含在图 6 中。通过移除不需要的颈部区域，颈部附近的伪影（蓝色框标出）被消除。

**领型与形状的不一致。** 可能有人注意到预测图像中的领型与目标单品图像存在一些差异。这些伪影背后的主要原因是人体解析器 [1] 没有针对颈部的标注，而把颈部/领部区域当作背景，因此模型在参考图像中保留了原有的领型。为避免该问题，我们可以用 [3] 增强我们的人体解析器以正确分割颈部区域，并重新训练我们的模型。图 8 展示了更新后模型的示例，它能够处理领型的变化。

![图 8](images/sfig8.png)

图 8：我们结合 [1] 与 [3] 中的人体解析器来正确分割颈部区域。因此，目标服装的领型与结果之间的不一致得到了妥善处理。为简洁起见仅展示粗结果。

**保留原有裤子区域。** 保留原有裤子区域的一种直接做法是把服装掩码之外的原始像素直接保留。但这会带来两个问题：(a) 如果目标单品比原有单品更短，被保留的区域会太小，在腿与目标单品之间产生空隙（见正文图 6 中第 1、4 行的非参数化结果）。因此我们重新生成腿部以实现无缝叠加。至于脸和头发区域，它们被单独隔离出来，因为它们很少被服装遮挡。(b) 与 PRGAN、CRN 等基线比较时可能不公平，因为它们在不使用掩码的情况下生成整张图像。

为完整性起见，我们分割出腿部区域并作为 VITON 的输入，原有裤子得以保留，但在腰部附近存在一些伪影，如图 9 所示。

![图 9](images/sfig9.png)

图 9：通过与脸/头发类似的方式处理裤子区域，VITON 能够保留原有的裤子区域。为简洁起见仅展示粗结果。

## 更多结果

图 10 展示了 VITON 在上述更新后的更多最终（精细化）结果——颈部区域附近的伪影与不一致被去除，原有腿部区域得以保留。

![图 10](images/sfig10.png)

图 10：VITON 的更多结果，颈部附近的伪影被移除、原有裤子区域被保留。前两行来自我们的虚拟试衣数据集，最后一行是来自 COCO 的野外结果。

## 参考文献（补充材料）

[1] K. Gong, X. Liang, X. Shen, and L. Lin. Look into person: Self-supervised structure-sensitive learning and a new benchmark for human parsing. In CVPR, 2017.

[2] J. Long, E. Shelhamer, and T. Darrell. Fully convolutional networks for semantic segmentation. In CVPR, 2015.

[3] F. Xia, P. Wang, L.-C. Chen, and A. L. Yuille. Zoom better to see clearer: Human and object parsing with hierarchical auto-zoom net. In ECCV, 2016.