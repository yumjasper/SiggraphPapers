# ProxyGI 历史归档

这份归档保存自研 ProxyGI 的旧设计、代码及其本地输出，不属于 [RenderFormer 官方复现与条纹测试](../../RenderFormer/reflection_benchmark/README.md)。

| 文件 | 内容 |
| --- | --- |
| [论文思路](ProxyGI_论文思路_从RenderFormer讲起.md) · [数学推导与架构](ProxyGI_四动作路由_数学推导与10GB架构设计.md) | 旧设计动机与四动作路由 |
| [第一性原理](ProxyGI_v1_大白话设计说明与三条第一性原理.md) · [因果诊断](ProxyGI_v1_交互修正与展厅退化_因果诊断.md) | 旧版本假设、退化与修正 |
| [项目与求解器说明](ProxyGI_5080/README_solver_v1.md) | 旧程序入口；源码、测量和预览位于 `ProxyGI_5080/` |
| [旧清点快照](旧设计与源码_移出范围核对单.md) | 搬迁前的 49 件清单、相对位置及哈希。快照不应当作最新目录结构 |
| [研究与讨论](../../RenderFormer/Notes/RenderFormer系列_研究与讨论.md) | 保留跨论文比较与历史研究正文 |

`ProxyGI_5080/` 已把旧设计源码和留存的运行结果归回同一目录；二进制权重、NPY/NPZ 数组、训练标签和批量初始化数据按需在本机查看，不随 Git 同步。历史文档中指向这些本地数据的路径，远端克隆不一定具备。
