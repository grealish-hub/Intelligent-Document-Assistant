# 智能文档问答助手｜当前版本接口文档

版本：1.1（依据 2026-10-09 文档处理模块拆分）
范围：项目内部 Python 接口、Gradio/CLI 入口、Chroma/SQLite/JSON 数据契约。  
需求编号见 [需求文档](REQUIREMENTS.md)；项目决策见 [交接文档](../PROJECT_HANDOFF.md)。

> 当前**没有对外 HTTP/REST API**。Gradio 事件调用 Python 适配函数；本文不是 OpenAPI 规范，也不承诺内部函数的跨版本兼容。示例类型省略具体对象创建细节，以实际源码为准。

## 1. 分层调用与默认配置

```text
Gradio 回调 / scripts.*
  → app/application.py 工厂
  → DocumentIndexingService / QuestionAnswerService / LearningService
  → DocumentProcessor / DocumentRetriever / LangGraph / MemoryStore
  → 本地文件、Chroma、SQLite、聊天模型与 Embedding 服务
```

| 配置对象 / 工厂（`app/application.py`） | 关键输入与返回 | 副作用 / 默认 |
| --- | --- | --- |
| `create_document_indexing_service(config: DocumentIndexingAppConfig | None) -> DocumentIndexingService` | `persist_directory`、`collection_name`、`memory_database_path`、`chunk_size`、`chunk_overlap` | 组装 Embedding、Chroma、处理器和已初始化的学习服务；默认集合 `learning_documents`，块 `1000/150`。 |
| `create_question_answer_service(config: QuestionAnswerAppConfig | None) -> QuestionAnswerService` | 同一 Chroma/SQLite 路径、`retriever_mode`、Top-K、上下文与记忆上限及两个开关 | 显式初始化 SQLite，组装检索器、DeepSeek 与单会话工作记忆；默认模式 `vector`、`retrieve_k=5`、文档上下文上限 6000 字符、两个长期记忆开关关闭。 |
| `create_learning_service(config: LearningAppConfig | None) -> LearningService` | SQLite 路径 | 初始化 SQLite；普通学习读取不创建聊天模型。 |
| `create_learning_consolidation_service(config: LearningAppConfig | None) -> LearningService` | SQLite 路径 | 只在请求整合草稿时额外创建聊天模型。 |
| `list_document_collection_names(persist_directory="data/chroma") -> list[str]` | Chroma 目录 | 只读返回已有集合名；不创建默认集合。 |

`QuestionAnswerAppConfig` 另有默认值：`working_memory_max_turns=5`、`memory_max_turns=3`、`memory_max_characters=1500`、`semantic_memory_max_concepts=3`、`semantic_memory_max_characters=1500`、`consolidated_memory_max_records=3`、`consolidated_memory_max_characters=1500`。页面初始集合名是 `ali_interview_markdown`，与应用/CLI 默认的 `learning_documents` 不同，调用方应显式核对。

## 2. 文档处理与索引接口（FR-01～FR-03）

`DocumentProcessor` 保留现有调用入口，内部组合 `MarkdownProcessor` 与 `MarkItDownConverter`。前者负责 Markdown 结构分析、切分和块 metadata；后者负责本地 PDF 的校验、MarkItDown 转换、空结果检查和 NFKC 归一化。`process_pdf()` 仍保存转换后的 Markdown，并固定用 `plain_text` 切分；页面仍仅支持原生 `.md` 上传。本次为内部职责拆分，已有方法签名与索引数据契约未变。相关离线测试已通过；真实 PDF 转换与 Gradio 页面交互仍待验收。

| 接口 | 输入 → 输出 | 主要约束与副作用 |
| --- | --- | --- |
| `DocumentProcessor.analyze_markdown_file(path) -> MarkdownStructureAnalysis` | 已存在的 UTF-8 `.md` 路径 → `heading_count`、`heading_levels`、`non_empty_section_count`、`recommended_mode`、`recommendation_reason` | 只读分析，不切分、不索引；围栏代码中的标题不计入。亦有纯文本 `analyze_markdown_structure(markdown)`。 |
| `DocumentProcessor.process_markdown_file(path, split_mode="markdown_headings") -> list[Document]` | `.md` 路径和 `markdown_headings` / `plain_text` → LangChain 文本块 | 校验后按指定模式切分；不向量化。空文件、错误扩展名、不存在或 UTF-8 解码失败会报错。 |
| `DocumentProcessor.process_pdf(path) -> tuple[Path, list[Document]]` | 本地 `.pdf` → 保存的 Markdown 路径及块 | 使用 MarkItDown；目前固定以 `plain_text` 切分，**未接入页面上传流程**。 |
| `DocumentIndexingService.index_markdown(path, *, split_mode="markdown_headings") -> DocumentIndexingResult` | 原生 Markdown 路径与最终选择模式 → 索引结果 | 写 Chroma，并尽力写 SQLite 感知。返回的 `memory_warning` 非空表示索引成功但附加感知失败。 |
| `DocumentIndexingService.index_uploaded_markdown(uploaded_path, *, split_mode, upload_directory="data/uploaded_markdown") -> DocumentIndexingResult` | Gradio 临时上传路径 → 稳定暂存路径上的索引结果 | 先保存内容哈希隔离的上传副本，后调用 `index_markdown()`；非法模式在暂存前拒绝。 |
| `DocumentIndexingService.list_indexed_documents() -> list[IndexedDocument]` | 当前集合 → `document_id`、`source_file`、`chunk_count` | 只读目录。 |
| `DocumentIndexingService.delete_document(document_id) -> DocumentDeletionResult` | 精确 ID → 删除块数、已清理上传路径、可选清理警告 | 删除 Chroma 块；仅在上传目录边界内清理副本，不删普通本地源文件。SQLite 历史记录不随之删除。 |

`DocumentIndexingResult` 字段为 `document_id: str`、`source_file: str`、`stored_path: Path`、`structure_mode: str`、`chunk_count: int`、`indexed_count: int`、`perception: DocumentPerception | None`、`progress: LearningProgress | None`、`memory_warning: str | None`。`DocumentDeletionResult` 字段为 `document_id`、`chunk_count`、`deleted_upload_paths: tuple[Path, ...]`、`cleanup_warning: str | None`。

每个索引块的关键 metadata：`document_id`、`source_file`、`source_path`、`section_path`、`section_title`、`content_type="markdown"`、`chunk_index`、`structure_mode`。`document_id` 是原文件内容 SHA-256 前 16 个十六进制字符加 `doc_` 前缀；Chroma 块 ID 为 `<document_id>_chunk_<chunk_index>`。同一文档重建时先按 `document_id` 删除旧块。引用使用 `source_file`、`section_path`、`chunk_index`，不是摘要或情景记忆 ID。

## 3. 检索与问答接口（FR-04～FR-07）

`app/retrieval/retrievers/base.py` 的 `DocumentRetriever` 协议要求 `retrieve(question: str, k: int = 5) -> list[Document]`。应用组装层的 `create_question_answer_retriever(config)` 按 `vector` / `bm25` / `hybrid` 返回相同协议。BM25/混合从现有 Chroma 集合只读加载正文建词法索引；不重新切分或写 Chroma。向量检索另有 `retrieve_with_scores()` 返回 `(Document, float)`，该分数是原始向量距离，不与 BM25 分数直接比较。

| 接口 | 输入 → 输出 | 约束 |
| --- | --- | --- |
| `QuestionAnswerService.ask(question: str) -> QuestionAnswerResult` | 非空问题 → 标准化问题、回答、引用、可选情景记忆 ID | 服务构造时编译一次图；调用执行检索、生成和已配置的记忆保存。空白问题报 `ValueError`。 |
| `QuestionAnswerService.clear_session() -> None` | 当前服务实例 → 无返回 | 只清除该实例的 `WorkingMemory`，不删除 SQLite 情景记忆。 |
| `build_context(documents, max_characters=6000) -> tuple[str, list[Citation]]` | 检索块 → 带 `[资料1]` 等编号的长度受控上下文及同序引用 | 引用只对应实际进入上下文的块；缺失必要 metadata 报错。 |

`QuestionAnswerResult` 为不可变对象：`question: str`、`answer: str`、`citations: tuple[AnswerCitation, ...]`、`episode_id: int | None`。每个 `AnswerCitation` 包含 `source_file: str`、`section_path: str`、`chunk_index: int`。无可用文档上下文时，生成节点返回固定资料不足提示和空引用，不调用聊天模型；若启用 SQLite 情景保存，该轮仍按工作流配置处理。工作记忆、概念和整合摘要仅作为辅助上下文，不能提供 `[资料编号]`。

## 4. 学习服务与记忆整理接口（FR-06～FR-11）

调用 `create_learning_service()` 后，`LearningService` 是页面和 CLI 的应用层入口；不建议页面直接写 `MemoryStore`。表中省略可选的 `created_at` 参数时，服务使用当前 UTC 时间。

| 用例 | `LearningService` 接口与返回 | 关键规则 |
| --- | --- | --- |
| 笔记与概念 | `record_note(content, document_id=None) -> int`；`record_concept(name, summary, user_understanding) -> int`；`list_recent_notes()`、`list_recent_concepts()` | 记录由用户主动输入；返回 SQLite 自增 ID。 |
| 感知、进度、建议 | `record_document_perception(documents, markdown_path) -> DocumentPerception`；`get_document_perception(document_id) -> DocumentPerception | None`；`get_progress() -> LearningProgress`；`get_suggestions() -> list[LearningSuggestion]` | 相同 `document_id` 的感知记录覆盖更新；提问统计是累计数。 |
| 历史与复习 | `list_recent_episodes(limit=20) -> list[QuestionAnswerEpisode]`；`get_concept_review_items(limit=3)` | 问答列表默认仅含未归档记录，按时间新到旧。自测问题采用固定规则。 |
| 只读旧记忆预览 | `preview_older_memories(before, record_types, limit=100) -> list[MemoryMaintenanceRecord]` | `before` 必须带时区；类型只接受 `episode`、`concept`、`note`；问答分支排除已归档记录。 |
| 整合草稿与保存 | `draft_episode_consolidation(before, limit=20) -> MemoryConsolidationDraft`；`save_memory_consolidation(summary, source_episode_ids) -> int`；`list_recent_memory_consolidations(limit=10)` | 草稿不落库，只由专用模型服务生成；保存要求摘要非空、来源 ID 唯一、仍活跃且最多 20 条。草稿含 `summary` 与 `source_record_ids`；保存结果保留来源 IDs。 |
| 归档与恢复 | `list_consolidation_source_episodes(consolidation_id) -> list[EpisodeArchiveRecord]`；`list_archived_episodes(limit=100)`；`archive_episodes(consolidation_id, episode_ids) -> None`；`restore_episode(episode_id) -> None` | 页面负责“明确确认”的交互，服务/仓库负责 ID 与状态校验。归档事务要么全部成功、要么全部不生效；恢复保留原 ID/内容。 |
| JSON 报告 | `export_report(output_path, generated_at=None, record_limit=5) -> Path` | UTF-8、版本 2；每类近期记录最多 `record_limit` 条，其中问答只含未归档项，进度仍统计累计问答。 |

`EpisodeArchiveRecord` 含 `episode_id: int`、`episode: QuestionAnswerEpisode`、`archived_at: datetime | None`。`QuestionAnswerEpisode` 含 `question`、`answer`、`citations: tuple[EpisodeCitation, ...]`、`created_at`；`EpisodeCitation` 与问答引用一样含来源文件、章节路径和块编号。`SavedMemoryConsolidation` 含 `consolidation_id`、`summary`、`source_episode_ids`、`created_at`。

### 报告 JSON 契约

`app/learning/support.py:write_learning_report()` 输出 `report_version=2`，时间为 UTC ISO 8601。结构如下；数组元素的字段见示例，不代表所有值都有内容：

```json
{
  "report_version": 2,
  "generated_at": "2026-09-29T00:00:00+00:00",
  "progress": {
    "document_count": 1,
    "question_count": 3,
    "note_count": 1,
    "concept_count": 1
  },
  "suggestions": [{"title": "复习", "reason": "示例原因", "next_action": "示例行动"}],
  "recent_records": {
    "notes": [{"content": "示例笔记", "document_id": null, "created_at": "2026-09-29T00:00:00+00:00"}],
    "episodes": [{
      "question": "示例问题", "answer": "示例回答",
      "citations": [{"source_file": "资料.md", "section_path": "章节", "chunk_index": 0}],
      "created_at": "2026-09-29T00:00:00+00:00"
    }],
    "concepts": [{
      "name": "示例概念", "summary": "示例总结", "user_understanding": "我的理解",
      "created_at": "2026-09-29T00:00:00+00:00"
    }]
  }
}
```

## 5. 页面与命令行入口

Gradio 由根目录 `web.py` 启动，页面在 `app/ui/web.py:create_demo()` 构建。页面回调返回供组件显示的文本/选项，并不是 JSON HTTP 响应。

旧记忆页面的日期输入接受 `YYYY-MM-DD`（按 UTC 零点解释）或带时区的 ISO 日期时间；不接受无时区的日期时间。归档控件展示最近最多 100 条已保存摘要和 100 条已归档问答，切换摘要或更改勾选后会撤销旧确认。

| 页面操作 | 适配函数 → 应用接口 | 展示或状态 |
| --- | --- | --- |
| 上传/分析/索引 | `analyze_uploaded_markdown()` → `DocumentProcessor.analyze_markdown_file()`；`index_uploaded_markdown()` → `DocumentIndexingService.index_uploaded_markdown()` | 结构建议、手动选择、索引结果/警告。 |
| 目录/感知/删除 | `get_collection_catalog()`、`get_document_perception_display()`、`delete_indexed_document()` | 集合目录、文档感知、删除块数及副本清理警告。 |
| 问答/新对话 | `ask_in_session()` → `QuestionAnswerService.ask()`；`SessionQuestionAnswerServices.clear()` | 答案、文档引用、情景 ID；只清当前会话工作记忆。 |
| 学习/整合 | `get_learning_center()`、`draft_episode_consolidation_preview()`、`save_learning_consolidation()` | 最近记录、可编辑草稿、确认保存的摘要。 |
| 归档/恢复 | `archive_learning_episodes()`、`handle_archive_selected_episodes()`、`handle_restore_archived_episode()` | 选择摘要及其来源 ID、显式确认、更新归档区和近期历史；成功归档清当前会话展示/工作记忆。 |

命令行从项目根目录用 `python -m scripts.<入口>` 调用；常用参数：

| 入口 | 必填与常用可选参数 | 效果 |
| --- | --- | --- |
| `scripts.index_markdown` | `<markdown_path>`；`--collection-name`、`--plain-text`、`--chunk-size`、`--chunk-overlap`、`--query`（可重复）、`--k`、`--memory-db` | 建立原生 Markdown 索引、记录感知并可选展示检索。默认 `1000/150`、集合 `learning_documents`。 |
| `scripts.ask` | `<question>`；`--collection-name`、`--retriever-mode vector|bm25|hybrid`、`--k`、`--max-context-characters`、`--memory-db` | 基于已有集合真实问答，显示回答、引用和可选情景 ID。 |
| `scripts.learning` | `add-note`、`add-concept`、`progress`、`report` 子命令；可选 `--memory-db` | 管理 SQLite 学习记录与 JSON 报告。 |
| `scripts.evaluate_*` | 各自的题集、集合、Top-K 等参数 | 评测入口，与产品问答操作分离；详情查对应脚本的参数解析。 |

## 6. 持久化契约与错误语义

`MemoryStore.initialize()` 创建表并对旧库的问答表幂等补 `archived_at`。SQLite 时间字段使用带时区的 UTC ISO 8601 文本；引用和摘要来源编号保存为 JSON 字符串。当前表：

| 表 | 主键与关键列 | 读取/更新语义 |
| --- | --- | --- |
| `question_answer_episodes` | `id`；`question`、`answer`、`citations_json`、`created_at`、可空 `archived_at` | `archived_at IS NULL` 为活跃；近期列表、旧问答候选和报告默认只读活跃；恢复清空该列。 |
| `semantic_concepts` | `id`；`name`、`summary`、`user_understanding`、`created_at` | 用户手写概念；暂不归档。 |
| `document_perceptions` | `document_id`；来源、格式、大小、模式、表格/图片数、时间 | 同 ID 覆盖当前感知结果。 |
| `learning_notes` | `id`；`content`、可空 `document_id`、`created_at` | 可写通用或关联文档笔记；暂不归档。 |
| `memory_consolidations` | `id`；`summary`、`source_episode_ids_json`、`created_at` | 保存用户确认的摘要及来源 ID。来源列表是 JSON 而非数据库外键；保存和归档由仓库方法显式校验。 |

错误边界：路径、扩展名、空文本、非法模式/数量/ID/时区主要抛 `FileNotFoundError`、`ValueError`、`TypeError` 或 `UnicodeDecodeError`；底层 Chroma、SQLite、模型或文件系统错误按原异常传播到应用/页面边界，由页面显示失败状态。两个例外必须明确区分：索引成功后感知记忆失败返回 `memory_warning`；文档块删除成功后上传副本清理失败返回 `cleanup_warning`。归档前的页面确认不替代仓库事务校验，也不能将部分完成误报为整批成功。
