# RenderFormer 实验归档

先读[实验与论文评析](实验与论文评析.md)：包含 V1.1 Large 与 V2 512 的官方示例复现、原始条纹测试、侧墙法线修正、等价网格切分对照，以及泛化、过拟合和 FFN 的证据边界。跑实验见[复现与归档](复现与归档.md)，官方复现原始指标在[官方示例目录](official_repro/)。

## 首轮条纹实验结论

同一场景和相机下，RenderFormer V1 Base 可以识别直视的粗、中条纹，但没有可靠还原镜内测试条纹。RenderFormer V2 512 恢复了镜内粗条纹，存在变形，并且没有恢复中、细条纹。RenderFormer++ 未跑：作者预印本表示接收后公开代码，在本次公开项目和模型索引中未找到可用的官方推理代码与预训练权重。

以下为**亮度归一化对比保留率**，由左到右对应 2、4、8 个黑白周期，镜内单条宽约 24、12、6 像素。参考图定义为 100%。

| 粗糙度 | 区域 | V1 Base：粗 / 中 / 细 | V2 512：粗 / 中 / 细 |
| --- | --- | ---: | ---: |
| 0.03 | 直视 | 71.8% / 62.3% / −2.3% | 49.4% / 4.2% / 2.2% |
| 0.03 | 镜中 | −1.9% / 1.2% / 0.2% | 61.1% / 0.1% / 1.7% |
| 0.12 | 直视 | 68.4% / 59.6% / −1.6% | 50.5% / 3.7% / 2.3% |
| 0.12 | 镜中 | −1.0% / 1.7% / 0.9% | 53.0% / −2.9% / 2.1% |

镜内粗纹的亮度剖面与参考 Pearson 相关：V2 分别为 0.78、0.89；V1 分别为 −0.45、−0.44。两套指标都在参考几何投影定位的固定位置测量，不为不同模型移动或拟合裁剪区域。归一化对比是亮带和暗带中央采样均值之差除以两者之和，再除以各自参考区域的同一比值。接近零或略负意味着在预期位置没有稳定、正确的明暗分隔。CSV 同时记录线性 HDR 的未归一化亮暗差与参考比。

## 场景与验证

- 同一块三档条纹板位于漫反射后墙前，黑白来自不同三角面材质，不用贴图。地板为 GGX 镜面，板可同时直视和经一次镜面反射看到。两个实验仅改变镜面粗糙度：0.03、0.12。
- 同一 2,577 三角面的网格、相机、材料参数及三角面光源。相机位置 `(0, -1.65, 0.69)`，目标 `(0, -0.01, 0.025)`，垂直向上为 Z，方形视场 39°。三组条纹宽度各占相同世界空间跨度。
- 512 × 512；模型为官方权重 FP16 推理，RTX 5080。参考为 Mitsuba 3.9.1 RGB 路径追踪、最大深度 8、2,048 spp、不降噪。对照图统一曝光和显示映射，EXR 保持线性 HDR。
- V1 以官方 Cornell Box 做正控，曾在初始低发光值的不同光源设置几乎输出黑图；该试跑未用于本文指标。正式测试改用与官方示例相同尺度和发光值的三角灯，参考和两个模型均用改后的几何和亮度；发光面的顶点绕序朝向室内。
- V2 使用官方漫反射/镜面参数映射器和 Qwen VAE。Windows 缺少原版编译稀疏内核，计算改用保持官方完整布尔掩码的 PyTorch SDPA，未开放任何原本不可见的位置；小型 FP32 同掩码单测与 FlexAttention 最大差 `3.5763e-7`。不做推理速度排名。
- 该结果只限这一场景和一跳反射。两模型的输入材质编码不同，Mitsuba 的实体 BRDF 是参考实现，不能用这一试验把差异归因给单一架构模块，也不能推断多跳反射、贴图高频或 V2 2048 的结果。

## 产物和复现

主目录 `main_results/` 内含两份对照图、六张 EXR、两模型的 raw 数组、输入 HDF5 和每组指标。官方代码使用 RenderFormer-Studio `b128481a48a8e77b8dbbd1d4fe68e72615f68ae9`，放在 `studio/`。环境为 Python 3.12、PyTorch `2.11.0+cu128`（从已有环境导入），其他依赖放 `deps312/`。关键依赖为 NumPy、h5py、Mitsuba、OpenCV、Diffusers、safetensors、einops、dacite、PyYAML、Hugging Face Hub、roma、Pillow、scipy 和官方推理额外依赖。脚本没有上传场景。

在本目录执行：

```powershell
$env:PYTHONPATH="$PWD/studio/src;$PWD/deps312"
$env:PYTHONIOENCODING='utf-8'
python scene.py input
python scene.py reference --spp 2048
python -m renderformer data compose-rf1 studio/examples/rf1/cbox.json --output main_results/control_cbox.h5
$env:PYTHONPATH=$null
python infer.py v1 --control main_results/control_cbox.h5
python infer.py v1
python infer.py v2
$env:PYTHONPATH="$PWD/deps312"
python measure.py
```

权重存放在 `weights/`，相应配置 JSON/YAML 和权重文件需同目录。ZIP 不附带第三方权重和环境：

| 子目录 | 来源 | safetensors SHA-256 |
| --- | --- | --- |
| `v1` | [microsoft/renderformer-v1-base](https://huggingface.co/microsoft/renderformer-v1-base) | `792bfdc27b3d1adf4f4b5803a6333d05aed940fbc7e659003e0de556cd5156a0` |
| `v2` | [RenderFormer/renderformer-v2: transformer_512](https://huggingface.co/RenderFormer/renderformer-v2/tree/main/transformer_512) | `1300bb526e7b1c5ec45081a1d48f274132d32a0189348242c3f0a920ece7f3f9` |
| `diffspec_mapper` | [RenderFormer/renderformer-v2: diffspec_mapper](https://huggingface.co/RenderFormer/renderformer-v2/tree/main/diffspec_mapper) | `2a5f05ce15a1af97769ccb830df70584156e7215f48a3feba1454e9b445fc5a5` |
| `qwen_vae` | [Qwen/Qwen-Image: vae](https://huggingface.co/Qwen/Qwen-Image/tree/main/vae) | `0c8bc8b758c649abef9ea407b95408389a3b2f610d0d10fcb054fe171d0a8344` |

其他来源：[官方推理代码](https://github.com/iamNCJ/RenderFormer-Studio)；[RenderFormer++ 预印本](https://arxiv.org/html/2606.30380v2)。
