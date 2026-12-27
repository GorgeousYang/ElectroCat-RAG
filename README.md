# 电子猫 ElectroCat-RAG

电子猫是面向 CO₂ 电还原与固液界面计算的本地文献检索系统。支持用中文检索英文论文、补充材料（SI）和软件手册，可通过 Codex、Antigravity 或命令行使用。

[检索架构](#检索架构) · [索引与增量更新](#索引与增量更新) · [25 题对照评测](docs/EVALUATION.md) · [公开样例与署名](docs/SOURCES.md) · [下载体验版](https://github.com/GorgeousYang/ElectroCat-RAG/releases/tag/v1.2.0)

## 原文定位示例

> 电子猫，Cu(100) 上的碱金属阳离子如何影响 CO₂ 活化？只看铜表面的研究，给我原文位置。

公开样例中，首条结果提到了 **0.22 eV**。[第 17 段](electrocat_kb/data/sample/PMC10799043.txt#L61-L62)显示，这个能垒对应 Cu–\*CO₂–H₂O 体系，不能直接归到某一种碱金属阳离子名下。比较不同阳离子的作用，可查看[第 15 段](electrocat_kb/data/sample/PMC10799043.txt#L55-L56)和[期刊原文](https://doi.org/10.1038/s41467-024-44896-x)。

上面的中文问法用于展示交互，实际排序会随 Agent 的英文改写变化。安装依赖和模型后，可用下方固定的英文检索词复现结果。本次公开样例实测的前三条结果均来自 DOI `10.1038/s41467-024-44896-x`，依次定位到第 17、15、12 段。段号对应样例文本。

```powershell
python -X utf8 -m electrocat_kb.cli search "Cu(100) alkali metal cations CO2 electroreduction activation" --top-k 3
```

## 常用命令

| 口令 | 功能 |
|---|---|
| 电子猫 + 问题 | 检索正文和 SI，按文件返回页码或段落。查参数时可在指定论文内继续检索。 |
| 存进电子猫 | 把 PDF、DOCX、TXT 或 Markdown 导入个人库。重复文件跳过，同 DOI 不同正文留待复核，支持单独补挂 SI。 |
| 更新电子猫 | 按来源查新，在副本中建立增量索引，校验后切换主库。支持查看失败清单和回滚。 |

默认 6 个只读 MCP 工具。个人收藏、主库更新单独执行。项目聚焦文献检索，不执行 VASP 计算或分子动力学分析。

## 检索架构

电子猫在本机完成解析、索引、召回和排序。通过 MCP 调用时，Agent 负责补充英文检索词、选择工具和组织带出处的回答。命令行和只读网页直接展示检索证据。

```mermaid
flowchart TD
    Q["中文问题 + 可选英文检索词"] --> R["化学式归一化与查询路由"]
    R -->|主题检索| B["SQLite FTS5 · BM25"]
    R -->|主题检索| V["BGE · 384 维向量"]
    B --> F["加权 RRF 融合与过滤"]
    V --> F
    F -->|具体参数| D["候选论文内补查正文与 SI"]
    F --> X["MiniLM 交叉重排"]
    D --> X
    R -->|给定 DOI| L["限定文献范围"]
    L --> B
    L --> V
    R -->|参数统计| P["SQLite 参数表与样本覆盖"]
    X --> E["证据片段、来源文件、版本和位置"]
    P --> E
```

### 1. 查询改写与化学式分词

在 `在Cu(111)上*CO吸附 Cs+ CO₂` 这条查询中，[分词器](electrocat_kb/retrieval/tokenizer.py) 会生成 `cu_111`、`ads_co`、`ion_cs_pos`、`co2` 等特征。晶面、吸附态和离子电荷都能参与词法匹配，同时保留普通词项以兼容不同论文的写法。

[查询改写](electrocat_kb/retrieval/query_opt.py)保留中文原问，合并 Agent 传入的 `query_en` 和领域词典生成的英文变体。路由同时检查中英文，区分论文、手册和教程。两个神经网络模型均面向英文，口语化中文超出词典范围时，补充英文术语有助于召回。可用英文词项不足时，系统跳过英文交叉重排。

### 2. 双路召回、融合与重排

下表对应[默认配置](electrocat_kb/config.yaml)和[检索实现](electrocat_kb/retrieval/search.py)。候选数是上限，各阶段仍会应用来源、文献和附件等过滤条件。

| 阶段 | 实现 | 默认行为 |
|---|---|---|
| 词法召回 | SQLite FTS5 + BM25 | 每个查询变体独立取前 40 个片段，保留软件标签、化学式和单位等精确匹配 |
| 向量召回 | BGE-small-en-v1.5 | 最多编码两个查询变体，每个片段取较高的余弦相似度，再选前 40 个。指定年份时跳过常规向量召回，精确匹配到单篇论文时可限定文档搜索 |
| 排名融合 | 加权倒数排名融合（RRF） | 按片段 ID 合并各路结果。每次命中贡献 `权重 / (60 + 名次)`，词法基础权重 1.0，向量权重 0.7。不同查询变体可另行降权 |
| 交叉重排 | ms-marco-MiniLM-L-6-v2 | 将问题与标题、章节、片段拼成输入对，常规查询重排前 20 个候选，默认返回 8 条。一般主题查询每篇最多保留 3 条，指定文献时放宽限制 |

融合使用名次，避免直接相加量纲不同的 BM25 分数和余弦相似度。[向量检索](electrocat_kb/retrieval/vector_index.py)通过 NumPy 只读内存映射加载 FP16 矩阵，每批最多取 32,768 行转为 FP32 做点积。模型不可用时仍可用 FTS5 检索。返回的 `backend` 标明检索路径，`confidence` 只描述匹配程度。

### 3. 参数定位与来源复核

以完整库评测第 1 题为例，词法检索和混合检索都把目标论文排在第一。但在词法检索的前 8 条结果里，目标论文的片段没有出现指定的 `400 eV`。这也是评测要同时记录论文排名和证据段落排名的原因。

- **未指定论文。** 对符合条件的具体参数题，在第一轮结果中选取最多两篇论文，提取 `cutoff`、`thermostat`、数值和单位等线索，限定文档补查。补查片段与原候选共同重排，候选总数最多 26 个。多篇比较题跳过这一步。
- **已知 DOI。** 用 `read_paper` 的 `query` 在该文正文和 SI 内检索，章节标题缺失时也能查找。用 `is_si=true` 只看补充材料，或用 `source_file` 指定附件。
- **需要上下文。** 用 `get_source` 的 `window=1..3` 读取前后相邻片段，限制在同一文档的同一文件内。PDF 标页码，DOCX 标切片序号，XML 标章节。作品 DOI、实际证据文件和版本分开返回，便于核对预印本与期刊版差异。

### 4. MCP 接口与结构化查询

[本地 MCP 服务](electrocat_kb/mcp_server/server.py)通过 stdio 处理 JSON-RPC 请求，默认开放以下 6 个只读工具。[Agent 调用规则](electrocat_kb/skill/SKILL.md)规定了英文改写、原文复核和引用格式。

| 工具 | 用途 |
|---|---|
| `search_kb` | 按问题检索证据，可排除 SI、预印本或个人库，也可限定含计算内容的论文 |
| `get_source` | 按 `block_id` 取回原文、相邻段和文件位置 |
| `read_paper` | 按文档 ID 或 DOI 浏览目录、章节、附件，或在文内重新检索 |
| `query_params` | 按字段和值筛选参数候选，返回原句、命中论文数、样本覆盖和截断信息 |
| `search_catalog` | 检索题录与摘要 |
| `list_tutorial_resources` | 列出库内登记的教程资源 |

[参数抽取器](electrocat_kb/ingest/params_extractor.py)用规则提取泛函、截断能、k 点、溶剂模型等字段。组合筛选不同参数字段时按文献求交集。例如，某篇文章同时提到 RPBE 和 VASPsol，只能说明两个条件在该文出现，仍需核对是否用于同一算例。未支持的筛选条件会显式返回，自动提取结果需回查原句。

## 索引与增量更新

| 数据层 | 存储方式 | 更新与校验 |
|---|---|---|
| 主库 | `kb.sqlite` 存文档、片段、FTS5 和参数表。向量矩阵与片段映射分别保存在 `vectors_fp16.npy` 和 `vector_meta.json` | 日常查询以 `mode=ro` 打开 SQLite。更新在新目录构建索引，只为新增有效片段编码 |
| 个人库 | 原件按文件哈希归档，`personal.sqlite` 保存文本、FTS5、参数和 FP16 向量 BLOB | 每份文件的索引写入同一事务。重复文件跳过，同 DOI 的不同正文留待复核，确认归属的 SI 可独立挂接 |
| 联合检索 | 只读挂载个人库，通过临时表和视图合并记录，并合并有效向量 | 返回 `source_store` 标明来源。传入 `include_personal=false` 可排除个人资料 |

[增量查新](electrocat_kb/maintenance/discover.py)按 OpenAlex、Crossref、Europe PMC 和 arXiv 分别记录时间窗口与分页进度。公开版首次回看 30 天，后续从各来源上次完成日期向前回看 30 天，未完成的窗口从已保存的游标继续。

[发布程序](electrocat_kb/maintenance/release.py)检查 SQLite 完整性、FTS 片段 ID、参数出处、向量行与元数据映射，并回查新增原件。通过后原子替换 `library/CURRENT` 指针。切换后若无法读取新证据，程序将指针恢复到上一版本。

## 实测结果

本地完整库含 **1,402 篇独立 DOI 论文、845 份 SI、40 份手册及 66 份教程**。规范文档共 120,536 条全文索引记录，其中 113,723 个非参考文献片段进入向量索引。

[25 题对照评测](docs/EVALUATION.md)固定题目、英文辅助词和过滤条件，关闭个人库。词法基线关闭向量召回和交叉重排，默认方案按查询类型选择检索路径。两组各运行一轮。

| 指标 | 词法基线 | 默认方案 |
|---|---:|---:|
| 前 8 条命中目标 DOI | 6/7 | 6/7 |
| 前 8 条有同一片段命中目标 DOI 和全部指定词项 | 5/7 | 6/7 |
| 目标 DOI 首次命中的平均倒数排名（MRR@8） | 0.857 | 0.786 |
| 主题与手册题命中指定词项及来源要求 | 11/11 | 10/11 |
| 虚构标识或域外问题返回空证据 | 3/4 | 4/4 |
| 前 18 道内容检索题耗时中位数，不含生成回答 | 0.79 秒 | 1.38 秒 |

默认方案多找到了 1 道题的指定证据段，但手册题少命中 1 道，且检索耗时增加。两组都漏掉了第 6 题指定的碘离子研究。题集较小，部分题目已包含目标数值，结果只衡量检索表现。可运行 `python tests/metrics.py` 从[逐题记录](docs/results.json)复核汇总指标。

**公开版**包含同一检索引擎、8 篇开放论文的正文选段、2 条项目自编索引指南和 430 个可检索片段。完整库与公开版分开，前述指标仅适用于完整库。自编指南用于演示软件标签检索，不代替官方手册。

## 开始体验

下载并解压到长期保留的可写目录，把根目录的 [安装说明](INSTALL.md) 交给 Agent。也可在 Windows PowerShell 用 Python 3.12 或 3.13 执行以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -X utf8 electrocat_kb/install.py --client codex
```

首次安装联网获取依赖和两个固定版本的 ONNX 模型，校验 SHA-256。之后可离线检索。使用 Antigravity 时将参数改成 `--client antigravity`。只想试试检索、无需注册客户端，可按[独立模式](INSTALL.md#独立模式)运行。

## 源码入口

- [化学式分词](electrocat_kb/retrieval/tokenizer.py) → [双语查询与路由](electrocat_kb/retrieval/query_opt.py) → [BM25、向量融合与重排](electrocat_kb/retrieval/search.py)
- [只读 MCP](electrocat_kb/mcp_server/server.py) · [Agent 规则](electrocat_kb/skill/SKILL.md) · [参数提取](electrocat_kb/ingest/params_extractor.py)
- [个人导入](electrocat_kb/maintenance/ingestion.py) · [发布校验和回滚](electrocat_kb/maintenance/release.py) · [集成测试](tests/integration.py)

本地检索与个人导入无需外部模型 API。在线 Agent 可能处理用户提问、附件和返回片段。敏感材料请先确认客户端的数据处理方式。仅导入有权使用的资料。
