# Lighting：光照、传输与渲染

| 分组 | 内容与入口 |
| --- | --- |
| `RenderFormer/` | [V1、V2、RenderFormer++、架构笔记和实测](RenderFormer/README.md) |
| `RADIANT/` | [中文解读](RADIANT/RADIANT_中文.md)、[论文转写](RADIANT/RADIANT_latex.md)、[参考文献下载清单](RADIANT/References/README_下载清单.md)及配图 |
| `PrecomputedLighting/CallOfDuty/` | [Improved Culling](PrecomputedLighting/CallOfDuty/COD_IW_Improved_Culling_中文.md)、[Precomputed Lighting](PrecomputedLighting/CallOfDuty/COD_IW_Precomputed_Lighting_中文.md)和配图 |
| `PrecomputedLighting/ModularRadianceTransfer/` | [Modular Radiance Transfer 中文笔记](PrecomputedLighting/ModularRadianceTransfer/Modular_Radiance_Transfer_中文.md)及配图 |
| `Reviews/` | [Neural GI 论文综述](Reviews/NeuralGI_论文综述.md) |
| `RelatedNeuralGI/` | [其他神经全局光照和光传输论文来源](RelatedNeuralGI/README.md)，含本地原件索引 |
| `Archive/ProxyGI/` | [历史 ProxyGI 设计与实验](Archive/ProxyGI/README.md)，与论文复现分开 |

## 维护约定

1. 论文解读、转写、配图和本地 PDF 放到各自主题目录；跨论文综述放 `Reviews/`，系列架构比较放 `RenderFormer/Notes/`。
2. RenderFormer 实验集中在 `RenderFormer/reflection_benchmark/`。记录模型、设置、对照图、CSV 和重跑入口；不与历史 ProxyGI 自研数据混放。
3. 已校验的 RADIANT 和旧归档清单重复件保存在本地 `Archive/LocalDuplicates/`，Git 只提交正式版本。PDF、ZIP、模型权重、环境依赖和可重新生成的批量原始数据仍在本地，阅读和验证优先使用索引、对照图和原始指标表。
