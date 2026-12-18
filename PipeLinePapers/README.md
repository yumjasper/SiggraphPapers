# 图形渲染管线论文与实验

| 主题 | 入口 |
| --- | --- |
| Geometry | [Nanite 与 WebGPU 虚拟几何公开资料笔记](Geometry/Nanite/Nanite_公开资料笔记.md)，以及独立的 WebGPU 虚拟几何示例 |
| Lighting | [光照论文、综述与实验索引](Lighting/README.md)，包括 [RenderFormer 官方复现与泛化对照](Lighting/RenderFormer/reflection_benchmark/实验与论文评析.md) |
| PostProcessing | [LUT 论文、中文笔记与配图](PostProcessing/LUT/) |

## 文件管理

- Git 保存笔记、转写、索引、配图、实验脚本和主要结果。原始 PDF、视频和压缩包遵循仓库既有忽略规则；各专题索引提供在线来源或本地资料位置。运行环境、模型权重、生成缓存和历史训练数组保持本地。
- `Geometry/Nanite/webgpu-virtual-mesh/` 是第三方 Apache 2.0 项目，保留为固定版本的 Git 子模块。若需要它，在仓库根目录运行 `git submodule update --init -- PipeLinePapers/Geometry/Nanite/webgpu-virtual-mesh`。
