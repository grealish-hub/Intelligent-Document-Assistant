# 智能文档问答助手：项目交接

更新日期：2026-09-29

## 1. 当前结论与协作方式

本项目以学习 LangChain、LangGraph 和软件设计为主要目标，参考 Datawhale Hello-Agents 第 8.4 节；不以一次性生成完整成品为目标。已由用户验收的主链路是：**原生 Markdown 结构分析与手动选切分模式 → Chroma 索引 → 向量/BM25/混合检索 → LangGraph 问答与引用 → 四类基础记忆 → 学习中心 → 问答记忆整合、可恢复归档与恢复**。

当前没有正在开发但尚待验收的功能。下一个目标需先与用户选定，不能把旧开发流水中的“下一步”当作当前任务。PDF/Word 等格式的**页面上传与统一转换成 Markdown**尚未实现，页面只有预留区。

当前版本的产品范围和验收标准见 [需求文档](docs/REQUIREMENTS.md)，Python/页面/数据契约见 [接口文档](docs/INTERFACES.md)。

- 默认中文，教师式、渐进式协作：每轮先说明目标、架构位置、输入输出、实现思路与改动位置，再由 Codex 直接修改，最后解释关键代码及原因。每轮围绕一个可验收主题。
- **测试和真实页面验收由用户执行**；Codex 写测试但不自行运行。区分“代码已写”“用户测试通过”“真实页面已验收”。
- 修改前先读本文件，再核对相关源码；保留用户现有改动和注释。不要读取或展示 `.env` 中的密钥。
- 实验证据不支持的功能不为凑数量而接入；若先前假设被否定，应明确修正结论。

## 2. 当前架构和入口

```text
web.py / scripts.*
    → app/ui/web.py（Gradio 事件、会话隔离）
    → app/application.py（配置、依赖组装）
    → app/documents/、app/qa/、app/learning/（应用服务与工作流）
    → app/retrieval/retrievers/、app/memory/（检索器与记忆仓库）
    → Chroma（文档块）+ SQLite（问答、概念、笔记、感知、整合摘要）
```

| 位置 | 主要职责 |
| --- | --- |
| `app/models.py` | DeepSeek `deepseek:deepseek-flash` 聊天模型（30 秒超时、无自动重试）；SiliconFlow OpenAI 兼容接口的 `BAAI/bge-m3` Embedding，`check_embedding_ctx_length=False`。配置来自 `.env`。 |
| `app/documents/processor.py` | 原生 Markdown/PDF 读取、MarkItDown 转换、结构分析、切分、稳定文档 ID 与块 metadata；默认块大小/重叠为 `1000/150`。 |
| `app/documents/indexing_service.py` | 上传暂存、索引、文档目录与精确删除、感知记忆记录。感知写入失败只警告，不把成功的 Chroma 写入误报为失败。 |
| `app/retrieval/retrievers/` | `base.py` 定义统一检索协议；`chroma.py`、`bm25.py`、`hybrid.py` 分别提供向量、中文 BM25 和双路 RRF。 |
| `app/retrieval/` | 评测规则、MQE 查询扩展及多查询原型；MQE 原型没有接入产品问答。 |
| `app/qa/workflow.py`、`service.py` | LangGraph 检索、生成、情景/工作记忆写入；`QuestionAnswerService` 对外提供 `ask()` 和 `clear_session()`。 |
| `app/memory/` | 不可变数据对象、SQLite 仓库与会话内 FIFO 工作记忆。 |
| `app/learning/` | 笔记、概念、进度、建议、JSON 报告、整合草稿、归档和恢复。 |
| `app/ui/web.py` | 文档库、问答、学习中心三标签页；按浏览器 `session_hash` 隔离问答服务。根目录 `web.py` 只负责启动。 |

命令行入口统一在 `scripts/`，离线测试统一在 `tests/`，运行格式为 `python -m scripts.<名称>`、`python -m tests.<名称>`。重要入口包括 `index_markdown`、`ask`、`learning`、`evaluate_retrieval`、`evaluate_bm25_retrieval`、`evaluate_hybrid_retrieval`、`evaluate_answer_generation`；`inspect_document` 用于 PDF 检查。旧的 `app/rag.py`、`app/workflow.py`、`app/web.py` 等路径已迁移或删除，不是当前源码入口。

## 3. 已完成的行为与设计边界

### 文档、索引、检索

- 页面目前只接收原生 `.md`。浏览器临时上传文件会按内容哈希暂存到 `data/uploaded_markdown/doc_<hash>/原文件名`，避免 Chroma metadata 指向随后被 Gradio 清理的路径。
- Markdown 结构分析只统计围栏代码块外、文字非空的 ATX 标题。至少两个有效标题且至少一个章节有正文时推荐 `markdown_headings`，否则推荐 `plain_text`。推荐只供参考，用户可覆盖；实际选用模式贯穿索引并写入块 metadata 与 SQLite 感知记忆。标题切分使用 `MarkdownHeaderTextSplitter`，长块再受递归字符切分限制。
- Chroma 块 ID 由稳定 `document_id + chunk_index` 构成；同文档重建索引前先删除旧块。页面删除按 `document_id` 精确执行，仅清理受控上传目录里的该文档副本，不触碰命令行索引的原始文件。
- 检索模式为 `vector`、`bm25`、`hybrid`，产品默认仍是 `vector`。BM25 从已索引的 Chroma 正文只读构建内存索引；中文使用单字和相邻双字。混合检索对向量与 BM25 各路 Top 10 按 `(document_id, chunk_index)` 去重，以默认 `rrf_k=60` 融合名次，不直接比较向量 distance 和 BM25 score。切换集合或检索模式会新建当前会话工作记忆。
- PDF 的 MarkItDown 转换及 NFKC 兼容字符归一化已存在于处理器，但转换标题可能不可信；页面“其他格式转 Markdown”只是占位。未来转换器应先产出统一 Markdown，再进入相同的结构分析、用户选择与索引流程。

### 问答、四类记忆与学习中心

- 核心工作流是 `retrieve → generate → save_episode → save_working_memory`，未注入某类记忆时省略相应节点。无可用文档资料时直接返回资料不足，不调用模型；回答和引用只以本轮检索资料为事实依据。
- `WorkingMemory` 保存当前会话最近轮次，不使用 LangGraph checkpoint，也不自动从 SQLite 回读全部问答。问答、回答和引用快照另存为 SQLite 情景记忆；“新对话”只清空当前会话工作记忆。
- SQLite 还保存手写概念、学习笔记、每份文档当前感知特征以及整合摘要。学习中心展示近期问答（最多 10 条）、进度、建议、笔记、概念及概念复习清单；版本 2 的 JSON 报告包含受限的近期记录。提问数是累计历史数量。
- 问答页有两个独立且默认关闭的开关：概念记忆和已确认的整合摘要。启用时仅在有文档上下文的问答中读取最近最多 3 条、格式化文本最多 1500 字符；它们只辅助理解学习背景，不能当作事实、引用或指令。整合摘要目前按全库保存时间取最新记录，没有按问题或文档筛选。
- 整合草稿由用户主动点击才调用聊天模型，最多读取截止时间前 20 条未归档问答；历史文本视为数据，过长答案明确截断。草稿可编辑，只有用户确认后才写入独立的 `memory_consolidations` 表并保存来源问答 ID，原问答不删除。
- **选择性遗忘只覆盖已保存摘要的来源问答**，不作用于概念、笔记或感知记录。用户在页面查看来源、逐条勾选并确认；SQLite 以可空 `archived_at` 做可恢复软归档，对旧数据库幂等补列。归档事务内复核全部 ID 确属该摘要且仍活跃，否则整批不生效。原文、引用、ID、摘要均保留。归档问答默认退出近期列表、旧记忆候选和报告的近期问答，但累计提问数不减；恢复按原 ID 清空归档标记。
- 归档成功会清空**当前浏览器会话**的工作记忆与问答展示；其他已打开会话不会被远程清空，须各自开启新对话。恢复不自动将旧问答装入工作记忆。整合摘要是否参与问答仍由独立开关决定。

## 4. 已验证的关键结论

用户已完成核心离线测试及相关真实命令/Gradio 验收，包括最新的归档与恢复页面闭环。离线测试主要使用假模型、假检索器和临时 SQLite；真实模型、Embedding、Chroma 与页面行为由用户单独验收。

| 资料 / 实验 | 结果及当前决策 |
| --- | --- |
| `阿里二面准备.md` | 原生 Markdown 切分 36 块；HashMap、数据库索引、TCP 握手三题 Top 1 命中。54 KB 文档扩展 20 题基础检索 Recall@3 为 20/20；结论只适用于该题集和文档。 |
| 222 KB《辨太阳病脉证并治法中篇》 | 18 题：向量 `1000/150` Recall@3 为 16/18、严格 Top 1 为 13/18；独立集合 `500/75` 为 17/18、14/18；`500/150` 同为 17/18、14/18。较短块在本题集改善召回，但不改变全项目默认配置。 |
| 同一 243 块 `500/75` 集合 | BM25 Recall@3 为 18/18、Top 1 为 17/18；向量+BM25 双路 RRF 为 18/18、Top 1 为 16/18。两者在 5 题诊断集的真实回答与引用均符合目标条文。单一文档不足以改变产品默认模式；中医题集只用于检索评测，不作医疗建议。 |
| MQE + 多查询向量 RRF | 边界 5 题 Recall@3 仍为 3/5，未解决目标条文召回，故不接入主链路；不要与上面已验证的“向量+BM25 双路 RRF”混淆。 |
| `Happy-LLM-0727.pdf` | MarkItDown 可转并建 301 块，但标题、代码和正文混杂，相关 `chunk 36` 对目标问法只排第 21；改为 `350/75` 产生 787 块也未改善。该 PDF 不适合判断正常 Markdown 标题切分质量，暂停继续调参。 |

页面曾短暂出现 Chroma `Error creating hnsw segment reader: Nothing found on disk`；数据仍在，完全重启后多次切换模式未复现。当前不重建索引、不加无依据的重试；若再现，先保存完整堆栈、集合名、操作顺序和 Chroma 版本。

## 5. 未完成项与后续选择

当前没有必须立即接续的编码步骤。与用户选定下一项时，再给出独立计划和验收标准：

1. **其他格式 → Markdown**：页面上传、MarkItDown 转换、质量检查和错误提示仍待做；转换结果复用现有 Markdown 分析与手动切分流程。PDF 标题不可信时安全降级，不能把代码中的 `#` 当标题。
2. **跨文档检索回访**：调整默认检索模式或分块配置前，先以跨领域题集比较 Recall@K、回答和引用。现有单文档结果不足以把默认从 `vector` 改为 BM25/混合，也不足以把 `500/75` 推广到所有文档。
3. **按需增强**：HyDE、reranker、PDF/OCR 质量增强、MQE 产品接入都未完成；只在高质量输入上出现明确问题且对照评测支持时考虑。
4. **非主线打磨**：概念复习清单当前是固定自测题模板。若用户选择扩展，可先提供模板选项；专属题持久化需另设计字段或表。

## 6. 命令与数据位置

命令从项目根目录运行；测试与真实验收均由用户执行。可使用虚拟环境：

```powershell
.\.venv\Scripts\python.exe web.py
.\.venv\Scripts\python.exe -m tests.test_memory
.\.venv\Scripts\python.exe -m tests.test_learning_support
.\.venv\Scripts\python.exe -m tests.test_web
.\.venv\Scripts\python.exe -m scripts.index_markdown <Markdown文件路径>
.\.venv\Scripts\python.exe -m scripts.evaluate_retrieval .\data\evaluations\ali_interview_retrieval_extended.json --collection-name ali_interview_markdown --k 3
```

- 默认 SQLite 为 `data/memory/learning.db`；Chroma 目录与集合由 `app/application.py` 配置。页面初始集合名为 `ali_interview_markdown`，应用/命令行配置默认值为 `learning_documents`，验收时须核对集合。
- 题集在 `data/evaluations/`。本地 SQLite 和 Chroma 集合属于用户数据；除非任务明确要求，不重建、不清理。完整离线回归可参照 `README.md` 逐个运行 `tests/test_*.py`。
