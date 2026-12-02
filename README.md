# SIGGRAPH / SIGGRAPH Asia 2024–2026 公开资料归档

本目录用于个人研究学习。当前批次覆盖六届第三方 Technical Papers 索引及其公开直链文件，不代表所有论文或全部会议资料均已下载。

## 目录结构

```
SiggraphPapers/
├── README.md                    仓库总览与使用说明
├── SUBMISSION_GUIDE.md          SIGGRAPH Asia 2027 投稿指南
├── requirements.txt             Python 依赖
├── docs/                        补充文档
│   └── 图形学三大会议2027投稿指南.md
├── scripts/                     全部可执行脚本
│   ├── download_public.py       公开索引抓取与批量下载
│   ├── build_inventory.py       生成 inventory 与目录状态
│   ├── verify_tracks.py         核对 2026 轨道与本地目录
│   ├── verify_volumes.py        核对 TOG 卷期元数据
│   ├── fetch_acm_pdf.py         ACM DL PDF 命令行下载器
│   ├── acm_pdf_gui.py           上述下载器的图形界面
│   └── 启动下载器.bat           Windows 双击启动 GUI
├── data/                        抓取产物与结构化清单
│   ├── indexes/                 六届公开索引快照与官方公告
│   ├── papers.json              主索引结构化条目
│   ├── inventory.json           补充会话论文清单
│   ├── ARCHIVE_STATUS.md        论文清单与主索引匹配情况
│   ├── sources.json             索引来源与条目统计
│   ├── download_log.jsonl       逐文件下载结果日志
│   ├── sig2026_tracks.json      2026 轨道记录
│   ├── sig2026_local_tracks.csv 2026 轨道与本地目录对照
│   └── sig2026_crossref_meta.json 2026 Crossref 卷期元数据
└── SIGGRAPH/                    论文原始资料（PDF、视频、附件，不入库）
    ├── 2025/<id>_<title>/
    └── 2026/<id>_<title>/
```

`SIGGRAPH/<year>/<id>_<title>/` 下的 `links.json` 记录该论文的标题、作者、原始目录及项目/代码/视频网址。PDF 与视频按原始文件类型保存，体积较大，默认由 `.gitignore` 排除，只保留在本地。

## 运行和续跑

当前 Windows 环境已安装依赖及 Microsoft Edge。脚本使用独立无登录浏览器读取公开目录，不接管个人浏览器。脚本均可在仓库根目录执行：

```powershell
python -u scripts/download_public.py
python scripts/build_inventory.py
```

GUI 下载器可通过 `scripts/启动下载器.bat` 启动，下载文件默认落在根目录的 `downloads/`（该目录不入库）。

迁移到其他 Python 环境时可以运行：

```powershell
python -m pip install -r requirements.txt
```

需要安装 Microsoft Edge，或自行调整 Playwright 的浏览器启动参数。

重复运行会跳过已存在的非空文件，重试失败请求；请不要同时启动多个下载批次。日志追加保存，统计历史日志时要区分批次及重复网址。

## 完整性与安全边界

当前范围优先为 Technical Papers 正文、附录、项目页和公开直链附件。索引不是官方权威全集，SIGGRAPH Asia 2026 主索引尤其不完整。会话目录用于补充缺漏，不能证明所有论文 PDF 已落盘。

代码仓库、YouTube 等流媒体、大型数据集仅保留链接，未完整镜像。Courses、Art Papers、Posters、Talks、展览等其他节目尚未全量归档。HTML 是页面快照，不保证所有图片、CSS 和脚本离线可用。

每个文件上限 1 GiB、单次文件下载时长上限 180 秒，页面最多解析 15 个直链附件。超过限制的资源及 HTTP 403/404、登录页等记录为失败，不绕过访问控制。PDF 检查文件签名，错误页面不会保存成 PDF。压缩包不解压，下载内容不执行。保留作者许可证，下载不意味着可以再分发。

## 投稿资料

官方 2027 公告确认 SIGGRAPH Asia 2027 于 2027 年 11 月 30 日至 12 月 3 日在东京国际论坛举行；截至本次核对，Technical Papers 截止日期尚未公布。2026 规则仅作为准备参考，不能当成 2027 最终规则。

SIGGRAPH 2027 投稿主页公布表单与冲突申报日期 2027-01-21、论文日期 2027-01-28、上传日期 2027-01-29。这是 SIGGRAPH，不是 SIGGRAPH Asia。
