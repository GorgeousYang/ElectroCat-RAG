# 电子猫 ElectroCat-RAG

**让电催化研究者从一句中文问题，找到可以回查的论文段落、补充材料和计算参数。** 支持在 Codex / Antigravity 对话里使用，也可以在本机独立检索。

[产品设计与取舍](docs/PRODUCT.md) · [25 题对照评测](docs/EVALUATION.md) · [公开样例与署名](docs/SOURCES.md) · [下载体验版](https://github.com/GorgeousYang/ElectroCat-RAG/releases/tag/v1.2.0)

## 一次检索能帮研究者做什么

> 电子猫，Cu(100) 上的碱金属阳离子如何影响 CO₂ 活化？只看铜表面的研究，给我原文位置。

用户往往还需要知道，论文里的数值属于哪个体系。以公开样例的一次检索为例，第一条命中给出了 **0.22 eV**。点进[原文第 17 段](electrocat_kb/data/sample/PMC10799043.txt#L61-L62)可以核实，这个数字对应 Cu–\*CO₂–H₂O 体系。直接把它填进某个阳离子的结果表会误导读者。相邻的[第 15 段](electrocat_kb/data/sample/PMC10799043.txt#L55-L56)讨论了不同阳离子的作用。检索工具返回来源和段落，Agent 负责解释与标注证据，研究者可以回到[期刊原文](https://doi.org/10.1038/s41467-024-44896-x)复核。

可复现的检索词为 `Cu(100) alkali metal cations CO2 electroreduction activation`。上面的中文问法用于展示交互，实际排序会随 Agent 的英文改写变化。

## 两分钟看懂产品

| 用户说什么 | 系统做什么 | 怎么验收 |
|---|---|---|
| 电子猫，查一下…… | 用中文原问与英文检索词召回证据。参数题可在目标论文内二次定位 | 能打开准确的文件和段落，区分正文与 SI |
| 存进电子猫 | 本地解析 PDF、DOCX、TXT 或 Markdown，按内容和文献身份查重 | 重复文件跳过，同 DOI 不同文件留待复核，单独的 SI 可以补挂 |
| 更新电子猫 | 按来源查新，给增量建立索引，校验后切换主库 | 能看新增、待核和失败清单，出问题可以回滚 |

默认 6 个只读 MCP 工具。个人收藏、主库更新单独执行。项目聚焦文献检索，不执行 VASP 计算或分子动力学分析。

## 实测结果

在本地完整库的 **1,402 篇独立 DOI 论文、845 份补充材料、40 份手册及 66 份教程**上跑了 25 道固定回归题。7 道定点题中，词法与混合检索都找到了 6 篇目标文献。要求**同一条结果同时命中目标 DOI 和指定原文词项**时，前 8 条命中从 5/7 提升到 6/7。混合方案的首条排序和延迟也有代价，详见[逐题报告](docs/EVALUATION.md)。

**公开版**包含同一检索引擎、8 篇开放论文的正文选段、2 条项目自编索引指南和 430 个可检索片段。完整库与公开版分开，前述指标仅适用于完整库。自编指南用于演示软件标签检索，不代替官方手册。

## 开始体验

下载并解压到长期保留的可写目录，把根目录的 [安装说明](INSTALL.md) 交给 Agent。也可在 Windows PowerShell 用 Python 3.12 或 3.13 执行以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -X utf8 electrocat_kb/install.py --client codex
```

首次安装联网获取依赖和两个固定版本的 ONNX 模型，校验 SHA-256。之后可离线检索。使用 Antigravity 时将参数改成 `--client antigravity`。只想试试检索、无需注册客户端，可按[独立模式](INSTALL.md#独立模式)运行。

## 工程入口

- [化学式分词](electrocat_kb/retrieval/tokenizer.py) → [双语查询与路由](electrocat_kb/retrieval/query_opt.py) → [BM25、向量融合与重排](electrocat_kb/retrieval/search.py)
- [只读 MCP](electrocat_kb/mcp_server/server.py) · [Agent 规则](electrocat_kb/skill/SKILL.md) · [参数提取](electrocat_kb/ingest/params_extractor.py)
- [个人导入](electrocat_kb/maintenance/ingestion.py) · [发布校验和回滚](electrocat_kb/maintenance/release.py) · [集成测试](tests/integration.py)

本地检索与个人导入无需外部模型 API。在线 Agent 可能处理用户提问、附件和返回片段。敏感材料请先确认客户端的数据处理方式。仅导入有权使用的资料。
