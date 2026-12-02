# FabricTryOn: Taming Image Editing Models for Garment Re-Texturing

> SIGGRAPH 2026 Conference Papers（Los Angeles, 2026-07-19~23，12 页）
> 作者：Jun Ma*（浙江理工大学 / Style3D Research）、Qian He†（浙江大学 CAD&CG 国家重点实验室 / Style3D Research）、Gaofeng He、Huang Chen（Style3D Research）、Chen Liu（浙大 CAD&CG / Style3D Research）、Xiaogang Jin（浙大 CAD&CG）、Yin Yang（University of Utah / Style3D Research）、Huamin Wang（Style3D Research）
> （* 工作完成于 Style3D Research 实习期间；† 项目负责人与通讯作者）
> DOI: 10.1145/3799902.3811105　项目页: https://style3d.github.io/fabric_tryon
> 本地材料：[原文 PDF](C:/Users/jasperyin/Documents/SiggraphPapers/SIGGRAPH/2026/0001_FabricTryOn_%20Taming%20Image%20Editing%20Models%20for%20Garment%20Re-Texturing/3799902.3811105.pdf)、[links.json](C:/Users/jasperyin/Documents/SiggraphPapers/SIGGRAPH/2026/0001_FabricTryOn_%20Taming%20Image%20Editing%20Models%20for%20Garment%20Re-Texturing/links.json)

---

## 一句话总结

把"换面料"从 3D 重建/渲染流水线里拉回到图像空间：用 MMDiT 图像编辑模型的 in-context 生成能力，把任务拆成"先擦掉旧面料、再贴上新面料"两步，中间产物是一张材质归一化图（material-normalized image）。

---

## 一、导师导读：这篇的读法

这是图形学里典型的"用生成模型替换传统几何管线"的工作。它的贡献不在于新网络结构，而在于三点，你要分开评估：

- 问题重定义：把 fabric try-on（含重量、刚度、摩擦等物理属性驱动下的悬垂形变）主动收窄为 re-texturing（固定几何与光照，只换材质外观）。这是一次有意的"降维"，也是全文最该被质疑的假设。
- 数据工程：在真实图像上自动构造 paired supervision，避开 3D 渲染数据带来的 sim-to-real gap。这是这类工作真正的壁垒。
- 轻量适配：两套 LoRA + rectified flow matching，不改 backbone 架构，保住基座模型的生成先验。

读的时候请一直带着一个问题：物理形变被放弃之后，"fabric try-on"这个名字是否还立得住？这是组会要重点讨论的点。

---

## 二、问题定义（Sec. 3.1）

### 2.1 与 garment try-on 的边界

- garment try-on（Han et al. 2018 一脉）：主要解决姿态与体型形变，把一件衣服穿到目标人身上。
- fabric try-on（本文）：保持衣物本身的几何与光照不变，只替换面料外观。

论文明确承认，完整的 fabric try-on 应当同时包含反射率建模与物理属性（重量、刚度、摩擦），会引发复杂几何形变；本文只做外观一个侧面。

### 2.2 外观模型

沿用图形学标准的成像公式，像素 x 处的观测值：

```
I(x) = R( G(x), L, M(x) )        (1)
```

G 为衣物几何，L 为场景光照，M 用二维图像隐式表示空间变化材质（albedo 与高光响应），R(·) 是渲染函数。

Fabric Removal（材质归一化）：把原始面料 M 映射到规范化面料 M_c（统一反射率模型、平坦 albedo），得到

```
I_base(x) = R( G(x), L, M_c )     (2)
```

它抹掉了材质相关的反射差异与纹理图案，但保留了原始光照下由几何引起的明暗。

Fabric Application（衣物重纹理）：

```
I'(x) = R( G(x), L, M'(x) )       (3)
```

### 2.3 为什么必须两步

直接用生成模型近似 p(I' | I, M') 一步到位会出问题：同一个外观可以由不同的 (G, L, M) 组合产生，存在歧义，套用新材质 M' 时结果不稳定。因此引入中间表示，把联合分布写成

```
p(I', I_base | I, M') = p(I_base | I) · p(I' | I_base, M')     (4)
```

这个分解把几何与光照从材质变化中分离出去。落到数据上还有一个关键论证：因为 I_base = I'_base 且 p(I_base | I) = p(I'_base | I')，所以可以独立建模 p(I_base | I) 与 p(I' | I_base, M')，不需要成对的真实输入 I。这是真实数据上能训起来的原因，也是全文最需要你验证的一步。

---

## 三、数据整理流水线（Sec. 3.2）

论文刻意不走 3D 建模 + 渲染（如 Lopes et al. 2025 那条路），而是直接在真实图像上建模，目的就是消灭 synthetic-to-real domain gap。监督数据由四元组构成：衣物图 I、材质归一化图 I_base、面料样例 M′、重纹理结果 I′。三阶段：

- Garment Identification：用 Qwen2.5-VL 做 VLM 分类，判定图中主体衣物类别；再用 Grounded SAM 拿精确分割 mask。类别先验 + 开放词汇分割的组合提升了定位鲁棒性。
- Fabric Extraction and Removal：用 Nano-Banana-Pro 做 text-guided editing，同时产出面料小样与材质归一化图（作者称其质量与可靠性优于其他同类编辑模型）；再用 Qwen2.5-VL 做结果过滤，保证与衣物图一致。
- 与替代方案对比（Fig. 5）：FabricDiffusion 提取面料需要手工裁剪，常错位或过度平滑；ZeST、MaTe 的灰度表示不够干净；MatSwap 通过 RGB↔X 得到的 irradiance map 保真度不足。
- Fabric Alignment：把面料图缩放到与衣物图同一高度，再乘尺度因子 s 控制纹理密度。自动化方式是离散采样一组尺度、逐一代入，取"平铺面料 vs 衣物区域"DISTS 最小的那个。缩放并加 mask 后的面料图即训练用 M′。

---

## 四、重纹理模型（Sec. 3.3）

基座选 Qwen-Image-Edit：支持多图编辑且一致性更好。条件图像 token 与文本 token 通过拼接融合，由 MMDiT block 处理。两个任务各训一个独立 LoRA，训练时并行，推理时串行。

Fabric Removal：把衣物 mask 编码为叠加在原图上的红色边界，得到控制图 I_red。相比"图像 + 独立 mask"的双路控制，单图编码成本更低、结构引导足够。用 rectified flow matching 学速度场 v_t = dz_t/dt = z_1 − z_0，其中 z_0 是目标图 latent，z_1 ~ N(0,I)，t ∈ [0,1]，z_t = t·z_1 + (1−t)·z_0：

```
L(θ_r) = E_{z_0,z_1,t} ‖ v_{θ_r}(z_t, t, h, z_red) − v_t ‖²      (5)
```

θ_r 为可训练 LoRA 参数，z_red 为 I_red 的编码 latent，h 为 Qwen2.5-VL 给出的语义引导 latent。

Fabric Application：条件换成两路，材质归一化图 I_base 和面料样例 M′。训练时面料预缩放到目标衣物尺寸，推理时尺度可由用户调：

```
L(θ_a) = E_{z_0,z_1,t} ‖ v_{θ_a}(z_t, t, h, z_b, z_m) − v_t ‖²    (6)
```

z_b、z_m 分别是 I_base 与 M′ 的 latent。这个"离线解耦、在线串联"的设计让 I_base 成为可复用资产——它本身就能当一个独立的"衣物去纹理"工具使用，这在应用侧是额外价值。

---

## 五、Tile Augmentation（Sec. 3.4，可选模块）

真实面料小样常常不可平铺，直接生成会出现可见接缝（论文 Fig. 8 有示例；基座偶尔能自动融合，但不稳定）。流程：

1. 把面料中心裁剪成正方形，切成四块后重排，使切边构成外边界；
2. 用 FLUX-Fill 在外部边界约束下对中心区域 inpaint（Cohen et al. 2003；Lagae & Dutré 2006；Sartor & Peers 2024），得到自可平铺面料；
3. 再平铺成 2×2 网格，裁剪并旋转菱形区域，与原方向对齐。

最终得到无缝可平铺、面积是输入 2×2 倍的面料。这里的关键取舍：目标不是像前人那样合成多样纹理，而是忠实于原面料。FLUX-Fill 的先验虽然平滑，但会把细粒度织物细节过度平滑，所以作者额外训了一个 LoRA φ 做域适配：

```
L(φ) = E_{z_0,z_1,t} ‖ v_φ(z_t, z_i, t, m, c) − v_t ‖²        (7)
```

z_i 是加 mask 的输入 latent，m 为 mask，c 为文本 prompt 编码。

注意论文自己的克制表述：该操作不可避免会给原纹理带来细微变化，因此把它定位成可选组件而非流水线必需环节。

---

## 六、实验（Sec. 4）

### 6.1 数据与指标

- 重纹理：训练用 200 组筛选后的 triplet（衣物图、面料样例、材质归一化图）；评测用 30 张衣物图 + 30 张面料小样，均带预设尺度。
- 面料保真：重纹理后的衣物区域与缩放后面料样例之间的 DISTS。
- 内容保持：对重纹理结果与原图各跑一次 fabric removal 模块，再算两者 LPIPS。这个"先归一再比较"的设计很聪明——它把材质差异从度量里消掉，只比较几何与 layout。
- 整体真实感：生成图与真实训练图之间的 KID。
- Tile 增强：80 张面料图训练；评测另取 250 张，各随机裁 4 个变体得到 1000 个样本，用 TexTile 评可平铺性、CLIP-Score 评面料保真。

### 6.2 与材质迁移方法的对比（Table 1）

对比对象是三个开源材质迁移方法（现有 garment re-texturing 方法 Jafarian et al. 2023、Zhan et al. 2024 代码不可得），另加闭源与无 LoRA 等配置作为消融性对照。表中 DISTS/LPIPS/KID 均为 ×100（KID ×1000）后的数值；用户研究一栏是"基线优于本文"的投票百分比，越低越好。

| 方法 | 配置（基座 / 策略 / 训练） | DISTS↓ | LPIPS↓ | KID↓ | Try-on 成功 | 面料保真 | 内容保持 |
|---|---|---|---|---|---|---|---|
| MatSwap | SD v1.5 / – / 全模型微调 | 24.68±2.41 | 13.97±8.00 | 12.43±2.08 | 0.0 | 0.0 | 0.0 |
| ZeST | SDXL / – / – | 26.85±2.78 | 11.45±7.54 | 11.21±2.44 | 0.0 | 0.0 | 0.0 |
| MaterialFusion | SD v1.5 / – / – | 27.81±3.38 | 14.02±6.61 | 13.79±1.86 | 0.0 | 0.0 | 0.0 |
| GPT-Image-1.5 | – / 2-Step / – | 20.97±3.57 | 18.62±8.62 | 8.66±0.90 | 11.2 | 14.7 | 6.4 |
| Nano-Banana-Pro | – / 2-Step / – | 16.07±4.16 | 8.89±4.89 | 9.51±0.82 | 23.5 | 38.8 | 22.5 |
| Kontext | – / 2-Step / LoRA | 22.65±3.75 | 11.45±5.18 | 10.70±2.09 | 15.5 | 13.0 | 13.0 |
| Qwen-Image-Edit | – / 1-Step / – | 27.71±9.15 | 8.19±4.84 | 10.90±1.99 | 5.7 | 10.3 | 7.4 |
| Qwen-Image-Edit | – / 2-Step / – | 22.84±7.30 | 9.95±5.51 | 11.15±2.04 | 6.8 | 5.8 | 8.2 |
| Qwen-Image-Edit | – / 1-Step / LoRA | 21.99±6.60 | 7.96±5.29 | 11.12±2.20 | 35.3 | 31.0 | 40.0 |
| **Ours** | Qwen-Image-Edit / 2-Step / LoRA | **20.01±4.28** | **6.80±3.56** | 10.34±2.10 | – | – | – |

读这张表的三个要点：

- 我们的优势主要在面料保真（DISTS 20.01）与内容保持（LPIPS 6.80），KID 上优势并不明显（10.34 甚至是中间值）。这说明方法强在"贴得准、保得住结构"，而不是整体分布拟合。
- 闭源 Nano-Banana-Pro 在 DISTS（16.07）上反而最好，但用户偏好它仍落后我们 23.5%/38.8%/22.5%——因为它的面料尺度不一致、材质混杂（论文 Fig. 2 专门举证）。
- 1-Step + LoRA（35.3/31.0/40.0）明显差于 2-Step + LoRA，直接证明了中间材质归一化表示的必要性。
- 公平性提醒：论文 Fig. 7 说明基线拿到的是完全平铺的面料，而本文用的是带 mask 的样例（因为白背景会削弱基线中 IP-Adapter 的特征注入）。这是对基线不利的设置在结构性上被补偿了，读结论时要记住这一点。

### 6.3 Tile 增强对比（Table 2）

指标为 ×100 数值，括号内数字是排名；末列 Avg. Rank 越低越好。

| 方法 | Avg. Rank↓ | CLIP-Score↑ | TexTile↑ |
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

这张表典型的"跷跷板"：Offset-Blend、Tiled-Diffusion 只在边界区域动手，CLIP 分数最高，但大重复图案在接缝处崩掉，TexTile 很差；CAT 系列靠生成多样性拿高 TexTile，却显著改动原面料，CLIP 垫底。本文不是每项第一，但平均排名最优。另外 Fig. 8 还报告了一个有意思的现象：重纹理模型对带接缝的输入面料偶尔能自动融合图案，但换成 tile-augmented 面料后结果更连贯——这就是把 tile augmentation 设计成可选的实证依据。

### 6.4 消融（Fig. 10 + Table 1）

三个维度：一步 vs 两步、有无 LoRA、基座模型（Qwen-Image-Edit vs Kontext）。

- 去掉两步（1-Step + LoRA）：Qwen 常在输入面料与原衣物之间产生材质混杂（material fusion）。
- 换 Kontext 作基座 + LoRA：能做 try-on，但细粒度细节（Case 4）与形状保持（Case 5）更差。
- 完全不用 LoRA：Qwen、GPT、Banana 各自表现为丢失几何细节（褶皱）、面料只是叠加而未真正融合、接缝不自然，且结果更像面料样例本身（DISTS 偏低）。作者的结论是：Qwen 无 LoRA 时不如闭源模型，但加 LoRA 后稳定超过所有基线——这正是"适配策略能解耦并重组面料与几何"的证据。

### 6.5 用户研究（Sec. 4.5）

成对偏好范式（Wang et al. 2023），每对含本文结果与一个竞争方法结果，按 try-on 成功率、面料保真、内容保持三项选择，并提供"无明显偏好"选项。20 名用户，每人针对 9 个竞争方法各评 5 个样本，即每人 45 对，合计 900 次评价。三项标准上均明显优于所有基线。

---

## 七、局限性（作者自述，Sec. 5）

- 只处理材质外观，不建模面料悬垂与物理属性驱动的几何形变。
- 非面料材质（domain gap 更大）仍不行。
- 面料厚度线索在"几何 vs 材质"之间歧义：薄面料被生成得过厚，厚/毛绒面料被生成得过薄；卷曲面料可能被误判成纹理而非几何（Fig. 9）。
- 不支持局部材质编辑，不支持几何高度复杂的衣物。
- 相比 3D 方法，没有多视角一致性，也不能对单块裁片（sewing pattern）做细粒度控制。

---

## 八、导师点评

值得肯定的地方：

- 问题切分干净。用中间表示 I_base 把"去纹理"与"加纹理"解耦，使真实图像上的弱监督训练成立。这个 trick 可以直接迁移到其他 appearance transfer 任务（鞋、包、家具布艺、汽车内饰织物）。
- 数据 pipeline 全用现成多模态模型串起来，可复制性高，不依赖私有渲染器，对工业落地友好。
- 用 DISTS 搜索面料尺度，把"物理尺度一致性"这个容易被忽略的隐性变量显式化了；而用"先归一化再算 LPIPS"来度量内容保持，是评价设计上的亮点，值得你在自己论文里借鉴。

需要质疑的地方（组会重点）：

- 物理正确性缺失是硬伤。"fabric try-on"在电商场景的核心诉求恰恰是悬垂感是否真实；只换纹理会让图案在褶皱处的拉伸不符合真实织物物理。作者把它写进 limitation 是诚实的，但这也意味着方法定位更接近"材质编辑"而非"试穿"。
- 评测规模偏小：30 张衣物 + 30 张面料，且对标的重纹理方法代码不可得，只能拿三个开源材质迁移方法代替。这属于"换了对手"，结论强度打折。
- Table 1 里 KID 上我们并不是最优，且 GPT-Image-1.5 与 Nano-Banana-Pro 的 DISTS 都低于我们。论文的叙述重心放在用户偏好上，这没错，但你应该警惕"指标选择即立场"。
- 中间表示 I_base 的质量上限就是整个 pipeline 的上限，但论文没有对 I_base 本身做定量评估（例如与人工标注的归一化图对比、或做下游一致性测试）。
- Tile augmentation 被列为可选，实际部署时"要不要开"缺少判据；LoRA 训在 FLUX-Fill 上，与主模型的域差异也未讨论。

可延伸的方向：

- 把 I_base 作为条件接入轻量 cloth simulation 或 neural garment deformation，做真正的 geometry-aware try-on。
- 用视频时序一致性约束扩展到动态试穿（与 DreamActor-M2 那条线合流会是很好的选题）。
- 把面料物理参数（厚度、刚度）作为显式条件，让"薄→厚"的歧义可控——这正好能修掉 Fig. 9 暴露的失败模式。

---

## 九、精读思考题

1. Eq.(4) 的分解假设 p(I_base | I) = p(I'_base | I') 成立的前提是什么？换一张光照、视角、体型都不同的图，还成立吗？如果不成立，会以什么形式暴露在结果里？
2. 为什么用 DISTS 而不是 LPIPS 或 CLIP 相似度来搜索面料尺度？三者的偏好差异在哪？用 CLIP 会不会让图案密度失真？
3. 两阶段独立训练、推理串联，误差如何累积？I_base 一旦把褶皱"抹平"得过头，第二阶段还能还原吗？能否改成联合微调提升一致性？
4. Table 2 中 Offset-Blend 的 CLIP 第一但 TexTile 第八，本文 Avg. Rank 第一却没有任何单项第一。这种"平均最优"在论文写作上是否足够有说服力？你会怎么补强？
5. Table 1 中 KID 不是最优，如何在论文里组织叙述才既不回避又不自伤？
6. 把 tile augmentation 从可选改成必选，会牺牲什么？作者为何选择保守表述？

---

## 十、复现清单

- 基座：Qwen-Image-Edit（MMDiT，多图编辑），语义引导用 Qwen2.5-VL，数据构造用 Nano-Banana-Pro，tile 增强用 FLUX-Fill + LoRA φ。
- 训练：两个 LoRA 分别对应 fabric removal 与 fabric application，独立并行训练；损失为 rectified flow matching（Eq. 5/6/7）；removal 阶段控制图用红色边界编码。
- 数据：200 组训练 triplet；评测 30 衣物 + 30 面料（预设尺度）；tile 增强 80 张训练、250 张 ×4 变体 = 1000 测试样本。
- 评价：DISTS（面料保真）、removal-then-LPIPS（内容保持）、KID（真实感）、TexTile + CLIP-Score（可平铺性）、20 人 × 45 对成对偏好。
- 主要门槛：Nano-Banana-Pro 与 GPT-Image 系列闭源不可复现，会直接影响你复现原文数值与对齐基线。