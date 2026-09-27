# 智能文档问答助手：学习与开发交接

更新日期：2026-09-27

## 1. 项目目标

使用 LangChain 和 LangGraph 重建 Datawhale Hello-Agents 教程第 8.4 节的智能文档问答助手。功能尽量与教程 demo 保持一致，不做无关扩展。更重要的目标是通过逐步实现培养学习者的项目能力：模块划分、接口设计、错误定位、质量验证和工作流编排。

参考教程：

- https://hello-agents.datawhale.cc/#/./chapter8/%E7%AC%AC%E5%85%AB%E7%AB%A0%20%E8%AE%B0%E5%BF%86%E4%B8%8E%E6%A3%80%E7%B4%A2?id=_84-%e6%9e%84%e5%bb%ba%e6%99%ba%e8%83%bd%e6%96%87%e6%a1%a3%e9%97%ae%e7%ad%94%e5%8a%a9%e6%89%8b
- 原教程示例：`code/chapter8/11_Q&A_Assistant.py`

## 2. 最终功能范围

### 文档处理

- 使用 MarkItDown 将 PDF 统一转换为 Markdown。
- 在标题结构可信时按 Markdown 标题层级切分。
- 在标题结构不可信时按段落和长度安全降级。
- 为每个文本块保存文档 ID、来源、章节路径、结构模式和块编号。
- 建立并持久化向量索引。

### 高级检索问答

- 基础向量检索。
- MQE：根据原始问题生成多个不同角度的查询，提高召回率。
- HyDE：生成假设答案并用它进行检索，提高语义匹配效果。
- 合并、去重和排序不同查询的候选文本块。
- 构建长度受控的上下文，由聊天模型回答并返回引用来源。

### 多层次记忆

- 工作记忆：当前会话、当前文档、最近问题和临时学习任务。
- 情景记忆：上传文档、提问、记录笔记等带时间的事件。
- 语义记忆：学习过的概念、总结和个人理解。
- 感知记忆：文档格式、大小、结构、表格、图片等特征。

### 学习支持

- 学习笔记。
- 文档数、提问数、笔记数和概念数等进度统计。
- 基于历史的学习建议。
- 记忆整合与选择性遗忘。
- 导出 JSON 学习报告。
- 最后接入 Gradio 页面。

## 3. 计划架构

```text
Gradio 界面
    ↓
应用服务 / LangGraph 工作流
    ├── 文档处理与索引工作流
    └── 检索、回答、记忆更新工作流
          ↓
LangChain 组件
    ├── ChatModel / Embeddings
    ├── Document / Text Splitters
    ├── Chroma / Retriever
    └── Prompt / Runnable
          ↓
持久化
    ├── Chroma：文档块和需要语义检索的记忆
    └── SQLite：事件、笔记、统计和关系数据
```

模型初始化与业务逻辑通过 `get_chat_model()` 和 `get_embeddings()` 解耦。

## 4. 当前文件及状态

### `app/models.py`

- `get_chat_model()` 已切换到 DeepSeek，当前模型为 `deepseek:deepseek-flash`，设置 `timeout=30`、`max_retries=0`。
- 之前的 OpenRouter 免费模型调用出现长时间无响应且后台无记录；本机公开端点连通性正常，但当前不再继续追查。
- `get_embeddings()` 仍使用 SiliconFlow OpenAI 兼容接口的 `BAAI/bge-m3`。
- 已为 `OpenAIEmbeddings` 设置 `check_embedding_ctx_length=False`：原生 Markdown 默认块大小为 1000 字符，可直接发送给 OpenAI 兼容服务，避免未知模型触发 tiktoken 分词表下载。
- API Key 和 Base URL 均从 `.env` 读取。不要读取或展示 `.env` 密钥。

### `app/document_processor.py`

- 已完成 PDF 验证、MarkItDown 转换、Markdown 保存、内容哈希文档 ID 和分块 metadata。
- MarkItDown 结果增加了 `unicodedata.normalize("NFKC", markdown)`，能修复部分 PDF 兼容字符，但仍有少量异常字形。
- 通过 `use_markdown_headings` 显式选择标题切分或纯文本降级；当前 PDF 使用默认 `False`。
- 默认分块恢复为 `chunk_size=1000`、`chunk_overlap=150`。
- 待清理小问题：空分块错误信息仍应从“MarkItDown 没有……”改为“Markdown 中没有……”。
- 已实现 `process_markdown_file()`：校验并以 UTF-8 直接读取本地 `.md` 文件，不经过 MarkItDown；原生 Markdown 默认按标题切分，调用方可显式降级为纯文本切分。
- 原生 Markdown 分支复用 `split_markdown()`，因此生成的 `document_id`、来源、章节路径、块编号和结构模式 metadata 与现有索引接口一致；不对原生文件执行 PDF 转换专用的 NFKC 标准化。

### `app/rag.py`

- 已移除 `PyPDFLoader` 和内部分块器，`DocumentRAG` 只接收 `DocumentProcessor` 产生的 `list[Document]`。
- `index_documents()` 使用 `document_id + chunk_index` 生成稳定 Chroma ID。
- 重新索引前先按 `document_id` 删除旧块，避免分块配置变更后留下多余块。
- 已实现 `retrieve()`、`retrieve_with_scores()` 和 `as_retriever()`。
- 已通过离线替身验证：原生 Markdown 分支生成的文本块可直接传入 `index_documents()`，沿用按文档 ID 删除旧块和稳定块 ID 的现有逻辑，无需复制 Embedding 或 Chroma 分支。

### `index_markdown.py`

- 已新增真实验收用命令行入口：接收原生 Markdown 路径，调用 `process_markdown_file()`、`get_embeddings()` 和 `DocumentRAG.index_documents()`，并可选打印多个检索问题的 Top-K 章节、距离和正文预览。
- 用户已使用 `阿里二面准备.md` 完成真实验证：标题切分得到 36 块，真实 Embedding 写入成功；HashMap、数据库索引、TCP 握手三个跨章节问题的 Top 1 均命中预期章节。
- 索引成功后会调用 `LearningService.record_document_perception()` 写入 SQLite 感知记忆，默认数据库为 `data/memory/learning.db`，可用 `--memory-db` 覆盖。成功时打印文档感知与学习进度；感知写入失败仅输出警告，不把已完成的 Chroma 索引误报为失败。用户已用原生 Markdown、真实 Embedding、Chroma 与 SQLite 完成端到端验证。

### MQE 原型

- `app/query_expansion.py`：`MultiQueryExpander.expand()` 使用聊天模型生成固定数量的 JSON 查询，并校验类型、数量和重复项。
- `app/multi_query_retriever.py`：保留原有的最小 distance 合并方法，并新增 `retrieve_with_rrf_details()`：原始查询和扩展查询各自取候选、按 `(document_id, chunk_index)` 去重、依据 RRF 名次分数融合，并保留命中该候选的查询列表供评测复查。
- `RetrievalCandidate` 现承载 RRF 分数与命中查询；RRF 的离线替身测试新增为 `tests/test_multi_query_retriever.py`，待用户执行。
- `scripts/evaluate_multi_query_retrieval.py` 新增真实 MQE + RRF 评测入口：读取题集和已有 Chroma 集合，调用 DeepSeek 生成扩展查询，展示 RRF Top-K、Recall@K 与每题生成的查询；不写入 Chroma 或 SQLite，待用户执行。
- 曾使用独立手工脚本验证查询扩展和 MQE 候选结果；由于该优化路线已暂停，脚本已清理，历史实验结论保留在本文档。

### `app/memory/`

- 已定义不可变的 `EpisodeCitation` 和 `QuestionAnswerEpisode`，表示回答引用快照与一次完整问答事件。
- 已实现 `MemoryStore`，集中管理 SQLite 路径、连接配置、事务和连接释放。
- `initialize()` 会创建父目录和 `question_answer_episodes` 表，可重复调用而不清空已有数据。
- `save_episode()` 会校验问题、回答、引用和带时区时间；引用序列化为中文可读 JSON，时间统一转换为 UTC ISO 8601 字符串，并使用参数化 SQL 写入。
- `list_recent_episodes()` 会按 `created_at DESC, id DESC` 读取最近记录，将 JSON 和时间字段还原为不可变数据对象。
- `with connection` 只负责事务提交或回滚，不负责关闭连接；当前所有读写路径均在 `finally` 中显式关闭连接，避免 Windows 文件句柄残留。
- 已定义不可变的 `SemanticConcept`，保存概念名称、概念总结、用户理解和创建时间。
- `initialize()` 还会创建独立的 `semantic_concepts` 表；`save_concept()` 与 `list_recent_concepts()` 使用参数化 SQL、UTC 时间标准化和按时间倒序读取，暂不接入 Chroma 或模型自动提炼。
- 已定义不可变的 `DocumentPerception`，保存文档 ID、源文件、格式、大小、结构模式、表格数、图片数和创建时间。
- `initialize()` 还会创建以 `document_id` 为主键的 `document_perceptions` 表；`save_document_perception()` 对相同文档执行覆盖更新，`get_document_perception()` 按文档 ID 读取当前感知结果，暂不接入文档处理工作流。
- 已新增不可变的 `LearningNote`，保存用户主动输入的笔记正文、可选关联文档 ID 和创建时间。
- `initialize()` 会创建独立的 `learning_notes` 表；`save_note()` 写入笔记，`list_recent_notes()` 可按时间倒序读取全部笔记，或按指定文档 ID 筛选。用户已执行离线测试验证。
- 已新增不可变的 `LearningProgress`，汇总已保存感知文档、问答情景、学习笔记和语义概念的数量；`get_learning_progress()` 使用独立聚合查询生成只读快照。用户确认继续下一项，按约定视为已完成离线验证。

### `app/learning/support.py`

- 已新增不可变的 `LearningSuggestion`，使用标题、产生原因和可执行下一步表达建议。
- `build_learning_suggestions()` 是不访问数据库和模型的纯函数：根据 `LearningProgress` 识别文档、问答、笔记、概念四个学习环节中尚未形成记录的部分；基础闭环完整时建议复习。当前代码待用户执行离线测试验证。
- 已新增 `write_learning_report()`：接收进度快照，生成包含格式版本、UTC 生成时间、统计数量和建议的 UTF-8 JSON 文件。报告版本已升级为 2，可受限导出最近笔记、问答情景和概念记录；每类记录由 `record_limit` 再次截断。当前代码待用户执行离线测试验证。

### `app/learning/service.py`

- 已新增 `LearningService` 作为学习支持应用服务：组合 `MemoryStore`、建议规则和报告导出，提供初始化、记录笔记、读取最近笔记、进度、建议与导出报告的统一入口。
- 服务不保存独立状态，也不包含检索、模型或界面逻辑；报告导出会先以相同 `record_limit` 读取三类最近记录，再交由报告函数进行二次截断。当前代码待用户执行离线测试验证。
- 已新增 `record_document_perception()`：从同一份已处理文本块的 metadata 提取稳定文档 ID、原始来源和结构模式，从指定 Markdown 文件统计表格分隔行与图片标记，再写入感知记忆。它会拒绝混合文档块，当前代码待用户执行离线测试验证。
- 已新增 `record_concept()` 与 `list_recent_concepts()`：由用户主动记录概念名称、客观总结和个人理解，复用语义记忆的现有 SQLite 校验与排序能力。用户已执行离线测试验证。

### `learning.py`

- 已新增学习支持命令行入口，统一使用 `LearningService`，提供 `add-note`、`add-concept`、`progress` 与 `report` 四个子命令；默认连接 `data/memory/learning.db`，可用 `--memory-db` 覆盖。当前代码待用户执行真实命令验证。

### `app/workflow.py`

- 已定义 `RAGState`，当前字段包括 `question`、`documents`、`context`、`answer`、`citations` 和可选的 `episode_id`。
- 已定义结构化引用 `Citation`，保存来源文件、章节路径和文本块编号。
- `build_context()` 会把检索文档转换为带 `[资料编号]` 的长度受控上下文，并保证引用顺序与资料编号一致。
- `create_retrieve_node()` 使用工厂函数把 `DocumentRAG` 和 `k` 注入检索节点。
- `create_generate_node()` 使用工厂函数把聊天模型和上下文长度注入生成节点；没有可用上下文时直接返回固定提示，不调用模型。
- 已实现 `create_save_episode_node()`：把状态中的引用字典转换为 `EpisodeCitation`，组成 `QuestionAnswerEpisode`，写入 SQLite，并把生成的 `episode_id` 写回图状态。
- 已实现 `create_save_working_memory_node()`：把状态中的问题、回答和引用快照组成 `WorkingMemoryTurn`，写入可选的会话工作记忆，不新增图状态字段。
- 已实现 `build_working_memory_context()`：优先保留最近问答轮次、以旧到新的顺序格式化，并受轮数与字符数双重上限控制。
- `create_generate_node()` 和 `build_rag_graph()` 现可选接收工作记忆读取配置；有历史时在本轮资料之前追加辅助对话上下文，并在提示词中明确历史不能作为事实依据。
- `build_rag_graph()` 接受可选的 `memory_store`。不传时保持无记忆模式：

```text
START -> retrieve -> generate -> END
```

- 传入已初始化的 `MemoryStore` 时使用情景记忆模式：

```text
START -> retrieve -> generate -> save_episode -> END
```

- 传入 `WorkingMemory` 时，会在回答后写入本轮会话快照；同时传入两种记忆时顺序为：

```text
START -> retrieve -> generate -> save_episode -> save_working_memory -> END
```

- 三类节点工厂的返回类型均使用内部 `Protocol` 表达，解决普通 `Callable` 丢失 `state` 参数名后与新版 LangGraph `StateNode` 协议不兼容的静态类型提示。

### `app/question_service.py`

- 已新增 `QuestionAnswerService` 作为问答应用服务：在构造时复用现有 `build_rag_graph()` 编译一次图，对外只提供 `ask()` 和 `clear_session()`。
- `ask()` 校验并规范化问题文本，执行完整检索问答流程，再将内部图状态收敛为不可变的 `QuestionAnswerResult`（问题、答案、引用、可选情景记忆 ID）；调用方不需要接触图中的 `documents` 与 `context` 中间字段。
- 服务通过依赖注入接收已配置的 RAG、聊天模型和可选两类记忆，不读取环境变量、不重复实现检索、提示词或记忆规则；传入 `MemoryStore` 时调用方仍需先显式 `initialize()`。
- `clear_session()` 仅清空当前实例持有的工作记忆，不删除 SQLite 中的情景记忆，供未来界面的“新对话”动作使用。用户已执行离线测试验证。

### `app/application.py`

- 已新增 `QuestionAnswerAppConfig` 与 `create_question_answer_service()`：集中创建真实 Embedding、Chroma `DocumentRAG`、DeepSeek 聊天模型、SQLite `MemoryStore` 和单会话 `WorkingMemory`，最后组装为 `QuestionAnswerService`。
- 配置对象集中保存 Chroma 目录、集合名、SQLite 路径和问答/记忆上限；未来 Gradio 或命令行只需传入配置，不直接创建底层依赖。
- 工厂显式初始化 SQLite，避免在 `QuestionAnswerService` 内产生隐藏持久化副作用；本轮不执行真实模型或向量请求。用户已执行离线测试验证。
- 已新增 `DocumentIndexingAppConfig` 与 `create_document_indexing_service()`：集中创建 Markdown 处理器、真实 Embedding/Chroma RAG 与学习服务，使命令行和后续 Gradio 上传入口复用同一索引组装规则。用户已执行索引服务离线测试验证。

### `app/indexing_service.py`

- 已新增 `DocumentIndexingService`：执行原生 Markdown 读取、切分、Chroma 写入、文档感知记录和学习进度读取，并返回不可变的 `DocumentIndexingResult`。
- 结果对象分离主索引结果与附加记忆结果：Chroma 写入成功但 SQLite 感知写入失败时，仍返回成功的文档/块数量，并在 `memory_warning` 中清晰说明附加记录失败原因，不把索引误报为失败。
- `index_markdown.py` 已改为调用该服务，保留原有参数和可选 Top-K 验收输出；当前代码待用户执行真实命令回归验证。
- 已新增上传暂存能力：浏览器上传的临时 Markdown 会按内容哈希保存到 `data/uploaded_markdown/doc_<hash>/原文件名` 后再索引，避免 Chroma metadata 指向会被 Gradio 清理的临时文件。当前代码待用户执行离线和真实界面验证。

### `ask.py`

- 已新增真实问答命令行入口：解析问题、Chroma 目录/集合名、SQLite 路径、Top-K 与资料长度上限，将其转换为 `QuestionAnswerAppConfig` 后调用真实应用组装入口与 `QuestionAnswerService.ask()`。
- 命令行会稳定输出问题、回答、每个引用的文件/章节/块编号，以及可选的 SQLite 情景记忆 ID；它不直接操作模型、Chroma、LangGraph 或 SQL。
- 默认集合为 `learning_documents`，可通过 `--collection-name` 指向已有原生 Markdown 索引集合。用户已使用 `ali_interview_markdown` 完成离线与真实命令验证，确认回答、引用展示和情景记忆写入主链路可用。

### `app/web.py` 与 `web.py`

- 已新增 `SessionQuestionAnswerServices`：使用浏览器 `session_hash` 管理服务端内存中的 `QuestionAnswerService`，同一页面会话可复用工作记忆，不同会话相互隔离；集合名变更时会创建新的服务，避免跨文档复用旧会话上下文。
- `web.py` 提供最小 Gradio `Blocks` 界面：集合名、问题输入、提交、答案、引用、状态和“新对话”按钮；页面关闭/刷新时通过 `unload` 移除会话服务引用。
- 界面回调仅调用 `app.web.ask_in_session()`，不直接操作 Chroma、模型、LangGraph 或 SQLite；错误会转成页面状态提示。“新对话”仅清空工作记忆，不删除 SQLite 情景历史。用户已完成离线与真实界面验证。
- Gradio 已新增折叠的“上传并建立 Markdown 索引”区域：选择 `.md` 文件后调用 `DocumentIndexingService`，展示文档 ID、块数量与进度，并把集合名同步回问答区。当前代码待用户执行离线和真实界面验证。

### `test_workflow.py`

- 使用手工构造的高质量 `Document`、`FakeDocumentRAG` 和 LangChain `FakeListChatModel` 完成离线工作流测试。
- 已同时验证无记忆模式和情景记忆模式；带记忆模式会在临时 SQLite 中回读记录，确认问题、回答、引用、时间和 `episode_id` 均正确。
- 已验证工作记忆模式：工作记忆能接收图生成的问答快照，容量超限时仅淘汰最旧轮次；与 SQLite 情景记忆同时启用时两者均正确保存。
- 已验证工作记忆读取侧：历史顺序和字符上限正确，生成消息同时包含历史与本轮资料，未传入记忆时提示词保持原样。
- 测试不访问 Chroma、Embedding、DeepSeek 或当前 PDF，专门验证节点连线、参数传递、状态合并、上下文编号、引用生成和情景记忆落库。
- 已追加问答应用服务测试：覆盖问题规范化、稳定结果对象、情景记忆 ID、会话工作记忆清空与空白问题校验；用户已执行。
- 已追加应用组装工厂测试：用替身覆盖模型、Chroma、SQLite 与服务构造，验证配置参数和初始化顺序，不访问真实网络或向量库；用户已执行。
- 已追加问答命令行测试：用假服务验证 CLI 参数到配置对象的映射、服务调用及答案/引用/记忆 ID 输出，不访问真实模型或 Chroma；待用户执行。

### `test_memory.py`

- 在系统临时目录中验证 SQLite 建表、两次写入、自增 ID、按时间倒序、`limit`、多引用 JSON 往返转换和时区统一。
- 测试结束时临时数据库可自动删除，说明读写连接均已释放。
- 已验证语义记忆两次写入、自增 ID、倒序读取、UTC 时间还原以及空白概念名称校验。
- 已验证感知记忆的首次写入、同文档覆盖更新、按文档 ID 读取、未找到时返回 `None` 和负数文件大小校验。
- 已验证学习笔记的关联文档与通用笔记、时间倒序、文档筛选、空结果和空白正文校验。
- 已验证学习进度统计在空数据库和四类记录混合写入后的准确计数。
- 已新增 `test_learning_support.py`，覆盖空记录、仅有文档、缺笔记与概念、学习闭环完整以及输入类型校验；待用户执行。
- 报告导出测试追加在 `test_learning_support.py` 中，覆盖自动创建父目录、固定 UTC 时间、JSON 结构、中文文本和每类最近记录的截断；待用户执行。
- 学习支持应用服务测试追加在 `test_learning_support.py` 中，覆盖笔记记录与读取、进度、建议、报告导出及其跨模块组合；待用户执行。
- 文档感知服务测试追加在 `test_learning_support.py` 中，覆盖处理块 metadata、原始文件属性、表格与图片标记统计、SQLite 回读和文档进度计数；待用户执行。
- 已验证语义概念服务的两条概念写入、最近排序、概念进度计数和报告中受限的最近概念。

### `test_document_processor.py`

- 使用临时原生 Markdown 文件验证标题切分的章节路径、稳定文档 ID、纯文本降级、文件后缀和空内容校验。
- 使用记录型向量库替身实际调用 `DocumentRAG.index_documents()`，验证生成块的 metadata 与删除旧块、稳定块 ID 的索引契约兼容；测试不创建真实向量或 Chroma 文件。

### `test_web.py`

- 已新增 Gradio 界面适配离线测试：用假服务验证同一会话复用服务、集合变更重建服务、会话清空/回收、引用格式与集合名校验；测试不启动浏览器、不创建模型或向量库。用户已执行。

### `test_indexing_service.py`

- 已新增文档索引应用服务离线测试：用处理器、RAG 和学习服务替身验证切分参数、索引写入、稳定结果对象、检索转发，以及 SQLite 附加记录失败不影响已完成索引的警告分支；用户已执行。

## 5. 已完成的实际验证

- `Happy-LLM-0727.pdf` 可成功转换并保存为 `data/markdown/Happy-LLM-0727.md`。
- 默认分块产生 301 个文本块，可写入并持久化到 Chroma。
- 同一分块使用自身完整正文查询时，能找回自身：`chunk 36 -> chunk 36`，distance 约为 `0.0001`，说明索引和查询处于同一向量空间。
- 分块从 301 临时改为 787 后再恢复 301，验证了按 `document_id` 删除并重建可清理旧分块。
- DeepSeek 可在约 2.7 秒内完成 3 个 MQE 查询生成及多路检索。
- 最小 LangGraph 已使用假检索器和假聊天模型完整执行，最终状态能正确得到 `documents`、`context`、`answer` 和 `citations`。
- `test_memory.py` 已通过：两条问答记忆可写入并按时间倒序还原，引用和 UTC 时间往返正确。
- `test_memory.py` 已通过：两条语义概念可写入并按时间倒序还原，空白概念名称会被拒绝。
- `test_memory.py` 已通过：文档感知结果可写入、覆盖更新并读回，负数文件大小会被拒绝。
- `test_workflow.py` 已通过：带记忆模式能完成 `generate -> save_episode -> SQLite`，无记忆模式不会产生 `episode_id`。
- `test_workflow.py` 已通过：工作记忆可选写入节点能在回答后更新会话，且不影响无记忆和仅工作记忆模式。
- `test_workflow.py` 已通过：生成节点能读取有限工作记忆辅助连续提问，且仍以本轮检索资料作为事实依据。
- `test_workflow.py` 已通过：问答应用服务能收敛工作流输出、写入可选情景记忆，并可单独清空会话工作记忆。
- `test_workflow.py` 已通过：真实应用组装入口能按配置创建各依赖，并显式初始化 SQLite；测试全程使用替身，不访问外部模型或 Chroma。
- `ask.py` 已通过：用户使用已有原生 Markdown Chroma 集合完成真实问答，确认检索、DeepSeek 回答、引用输出和 SQLite 情景记忆写入均正常。
- `web.py` 已通过：用户完成最小 Gradio 界面的离线与真实验收，确认单会话问答、引用展示和“新对话”交互可用。
- `test_document_processor.py` 已通过：原生 Markdown 可直接按标题或纯文本切分，且生成块可被现有索引接口接受。
- 以上测试均使用假依赖和临时数据库，证明当前工作流与情景记忆主链路不依赖真实检索质量和外部模型服务。

### 已清理的一次性实验脚本

- 已删除 `test_model.py`：只执行一次真实模型连通性调用，不能作为稳定离线回归测试。
- 已删除 `test_rag.py`：绑定质量不佳的 PDF 和特定诊断文本，已由原生 Markdown 验收入口取代。
- 曾删除旧的 `test_query_expansion.py` 与 `test_multi_query_retriever.py`：它们对应当时暂停的 MQE 路线。现因结构可信大文档出现明确 MISS，已重新建立 RRF 专用的 `tests/test_multi_query_retriever.py`；查询扩展器的单独测试仍待后续补充。
- 继续保留 `test_document_processor.py`、`test_memory.py`、`test_workflow.py` 和 `test_learning_support.py`，它们覆盖仍在演进的核心功能且不依赖外部模型。

## 6. 当前问题、实验结论与暂停决策

### 源 Markdown 结构不可信

- MarkItDown 未恢复 PDF 的真实视觉标题。
- Python 注释行被输出为 `# `，若启用 `MarkdownHeaderTextSplitter` 会被误当一级标题。
- 正文、代码、页面噪声与部分异常兼容字符混杂，造成单个文本块内含有多个主题。
- 因此当前保持 `use_markdown_headings=False`，章节 metadata 降级为“无标题正文”。

### 检索质量实验

- 查询“多头注意力机制如何拟合不同的关系？”时，真正解释概念的 `chunk 36` 在 301 个候选中排名第 21，distance 约为 `1.2000`，而 Top 5 主要是无关代码。
- 将分块临时改为 `350/75` 会产生 787 块，相关块的诊断排名没有改善，因此已恢复 `1000/150`。
- MQE 能生成合理的 3 个扩展查询，但当前“按跨查询最小 distance 排序”的候选融合未将 `chunk 36` 提升到 Top 10。

### 暂停决策

当前不继续针对这份 PDF 优化检索，也暂不实现 RRF、HyDE、reranker 或 PDF 增强清洗。将已实现的 `DocumentRAG.retrieve()` 视为可用基础接口，并优先扩充原生 Markdown 文件直入切分和索引的分支。

项目整体完成后：

1. 优先换用标题结构可信的原生 Markdown，或更高质量的 PDF 转换/OCR 结果。
2. 重新验证基础向量检索、分块和引用 metadata。
3. 若仍需要，再接续 RRF、HyDE、reranker、代码/正文分离与 PDF 质量评估。

## 7. 当前学习进度

- 阶段一文档处理基础版完成。
- 阶段二向量索引与基础检索完成。
- MQE 查询生成和候选合并原型已完成，质量优化暂停。
- 阶段三最小 LangGraph 问答工作流完成，已通过离线测试。
- 阶段四的 SQLite 基础和问答类情景记忆主链路完成；上传文档、笔记等其他事件类型尚未加入。
- 阶段四的基础工作记忆完成，已通过添加、读取、容量淘汰和清空的离线测试。
- 阶段四的语义记忆结构化基础完成，已通过 SQLite 写入、读取、排序和必要字段校验。
- 阶段四的感知记忆结构化基础完成，已通过 SQLite 写入、覆盖更新、读取和必要字段校验。
- 阶段五已完成工作记忆的写入与提示词读取整合，并已由用户执行离线测试验证。
- 阶段六的学习笔记结构化基础完成，已由用户执行离线测试验证。
- 阶段六的学习进度统计基础已完成；用户确认继续下一项，按约定视为已完成离线测试验证。
- 已完成基础学习建议代码，等待用户运行离线测试确认。
- 已完成学习报告 JSON 最小导出代码，等待用户运行离线测试确认。
- 已完成学习支持应用服务代码，等待用户运行离线测试确认。
- 已完成文档感知记忆的应用服务写入代码；用户确认端到端索引命令已成功执行。
- 已完成原生 Markdown 索引入口到文档感知记忆的接入，并已由用户用真实命令验证。
- 已完成语义概念的应用服务入口代码，并由用户执行离线测试验证。
- 已完成学习支持命令行入口代码，等待用户执行真实命令确认。
- 已完成真实问答应用组装入口，并由用户执行离线测试验证。
- 已完成真实问答命令行入口，并由用户完成离线和真实端到端验收。
- 已完成最小 Gradio 问答界面，并由用户完成离线与真实界面验收。
- 已完成文档索引应用服务代码，用户已完成离线测试，等待真实命令回归验证。
- 已完成原生 Markdown 分支的文件读取、切分和索引接口兼容性验证；用户已完成真实 Embedding、Chroma 写入和检索验收，确认基础检索链路正常。
- HyDE、reranker 和 PDF 增强处理仍未实现。RRF 已恢复为仅用于大文档检索评测的实验能力，尚未接入问答工作流；是否保留取决于与基础检索的对照结果。
- 已理解：分块 metadata、稳定 ID、删除重建、Top K、向量 distance、自检查询、多查询扩展、去重、跨查询分数可比性、TypedDict 图状态、局部状态更新、节点工厂、闭包、Protocol、节点连线、图编译、dataclass、SQLite 表结构、参数化 SQL、事务、连接释放、JSON 序列化和时区统一。

## 8. 后续功能模块路线图

以下顺序是当前已经确定的开发路线。继续遵守小步骤原则，每次只实现并验证其中一个边界明确的目标。

### 阶段四：多层次记忆

#### 4.1 记忆数据结构与 SQLite 基础（基础版已完成）

- 已建立问答情景记忆数据边界、SQLite 连接、建表、写入和最近记录读取。
- SQLite 负责事件、笔记、统计和关系等结构化数据；需要语义检索的内容后续可再接入 Chroma。
- 数据库路径、连接生命周期、时间格式和 JSON 字段序列化需要集中管理，避免散落在节点和界面代码中。

#### 4.2 情景记忆（问答主链路已完成）

- 已保存一次问答的 `question`、`answer`、`citations` 和创建时间，并把保存节点接入可选记忆工作流。
- 上传文档、记录笔记等其他情景事件等对应模块出现后再扩展，当前不提前设计空接口。
- 当前带记忆工作流为：

```text
START -> retrieve -> generate -> save_episode -> END
```

#### 4.3 工作记忆

- 已定义不可变的 `WorkingMemoryTurn`，用于保存会话内一轮问题、回答和引用快照。
- 已实现内存中的 `WorkingMemory`，管理当前文档、临时学习任务和最近问答；容量满时自动淘汰最早轮次，不会影响 SQLite 情景记忆。
- `RAGState` 仍承担单次图运行状态；工作记忆已在回答后写入，并在下一轮生成前作为长度受控的辅助上下文读取；仍不接入 LangGraph checkpoint。

#### 4.4 语义记忆

- 已实现 `SemanticConcept` 及概念的创建、最近记录读取；概念名称、总结、用户理解与创建时间独立于问答情景记忆保存。
- 当前只完成结构化写入和读取；后续根据“是否需要按语义找回概念”的实际需求再决定是否同步写入 Chroma。

#### 4.5 感知记忆

- 已实现 `DocumentPerception`、写入和按文档 ID 读取；同一稳定文档 ID 的处理特征只保留最新结果。
- 当前只完成结构化存储；后续再由应用服务调用，并决定是否据此选择转换或切分策略。

### 阶段五：记忆与问答工作流整合

- 情景记忆写入节点、工作记忆写入节点和工作记忆提示词读取均已接入；后续继续加入其他必要的记忆读取和写入节点。
- 明确哪些记忆参与提示词，哪些只用于统计和历史记录，避免把所有历史无差别塞入模型上下文。
- 为记忆失败设计清晰边界，避免一次持久化失败破坏已经生成的回答。

### 阶段六：学习支持

- 实现学习笔记的创建、查询与关联文档。
- 统计文档数、提问数、笔记数、概念数和学习活动。
- 基于已有问答、笔记和概念生成个性化学习建议。
- 实现记忆整合与选择性遗忘，避免长期数据无限重复累积。
- 导出包含学习记录、统计、概念和建议的 JSON 学习报告。

### 阶段七：应用服务与 Gradio

- 增加应用服务层，统一组织文档处理、索引、工作流调用、记忆与学习支持，避免 Gradio 直接操作底层组件。
- Gradio 页面最终提供文档上传与索引、问题输入、答案和引用展示、笔记、学习进度、建议及报告导出。
- 为长耗时步骤增加明确的进度或错误提示，避免模型调用或文档处理时界面看起来“卡住”。

### 阶段八：整体复测与检索质量回访

- 使用标题结构可信的原生 Markdown，或更高质量的 PDF 转换/OCR 结果重新进行端到端测试。
- 重新评估分块、基础检索、引用 metadata 和最终回答质量。
- 只有在高质量输入下仍存在明显召回问题时，才继续实现或恢复 MQE 融合、RRF、HyDE、reranker、代码与正文分离、PDF 质量评估等增强功能。
- 完成离线测试、真实模型集成测试和 Gradio 主流程验收。

## 9. 当前 Gradio 完整页面与验收

本轮已将已有后端能力一次性接入 `web.py` 的三个标签页，并已由用户完成真实界面验收：

- **文档库**：上传原生 Markdown、建立索引、显示索引结果、刷新当前 Chroma 集合的文档目录，并可通过用户选择的稳定 `document_id` 删除一份文档的全部文本块。删除成功后会同时清理该浏览器上传副本；只有位于 `data/uploaded_markdown/doc_<document_id>/` 的 Markdown 文件才允许删除，命令行索引的本地源文件不会被触碰。若上传副本清理失败，页面会把该警告和已完成的向量删除分别展示。
- **问答**：保留集合名、连续问答、引用、情景记忆状态和“新对话”工作记忆清空功能。集合名位于页面顶部，三个标签页共用，避免上传和问答使用不同集合；它是允许手动输入新值的下拉框，页面加载或点击“刷新集合列表”会显示本地 Chroma 的已有集合。
- **学习中心**：展示 SQLite 中的进度、建议、最近笔记和概念；支持保存笔记、保存结构化概念，并可导出带 UTC 时间戳的 JSON 学习报告。
- `app/rag.py` 新增按 metadata 汇总 `IndexedDocument`、读取已有集合名，以及按 `document_id` 精确删除并保留来源路径的能力；`app/indexing_service.py` 再执行受目录边界约束的上传副本清理，页面不直接操纵 Chroma 或文件系统。
- `app/application.py` 新增 `LearningAppConfig` 和 `create_learning_service()`，使索引和页面使用同一个明确初始化的 SQLite 组装入口。
- `test_web.py` 已扩展为离线替身验证会话隔离、目录显示/删除、学习中心读取、笔记、概念和报告路径；`test_indexing_service.py` 已扩展为验证目录和删除调用的服务转发。用户已完成前端相关验证。

前端验收已完成，以下记录保留为已执行的验收路径：

1. 运行 `python test_indexing_service.py` 与 `python test_web.py`。
2. 启动 `python web.py`，确认顶部集合下拉框显示已有 Chroma 集合；在“文档库”刷新 `ali_interview_markdown`，确认能看到此前混入的两份文档。
3. 选择“第二章 智能体发展史.md”对应条目，点击删除；再次刷新，确认它消失，而“阿里二面准备.md”仍存在；检查 `data/uploaded_markdown/doc_20582b9c843c8a5c/` 已不再保留该 Markdown 文件。
4. 将“第二章 智能体发展史.md”重新上传到新集合（例如 `agent_history_markdown`），并分别在两个集合中提出对应问题。
5. 在“学习中心”保存一条笔记和一个概念，刷新后确认计数增长；点击导出并下载 JSON 报告。

当前仍优先支持结构可信的原生 Markdown；PDF 上传及其质量风险继续遵循暂停决策。下一阶段进入整体检索质量复测：先建立包含问题、预期章节与实际 Top-K 的可重复检索基线，再根据失准类型决定是否恢复 MQE、RRF、HyDE 或 reranker。

### 检索质量回访：当前第一步（代码待用户验证）

- 已新增 `app/retrieval_evaluation.py`：纯评测规则层，定义人工标注题、Top-K 结果和命中判定。只有当候选块的 `source_file` 与 `section_path` 同时匹配题集期望时，才计为一次 Recall@K 命中。
- 已新增 `evaluate_retrieval.py`：真实命令行入口，只创建 Embedding 与指定 Chroma 集合并调用基础 `retrieve_with_scores()`；不调用聊天模型、不生成答案、不写入向量库或 SQLite。
- 已新增 `data/evaluations/ali_interview_retrieval.json`：初始三道已知章节题构成第一份基线题集；用户已执行真实评测，三题均在 Top 1 命中预期章节，Recall@3 为 3/3。该结果仅证明基础链路对已知直接提问有效，不能代表总体质量。
- 题集已扩充至六题：新增 HashMap 长链优化（同义改写）、B+ 树降低磁盘 I/O（相近概念）以及缓存未命中后的读路径（跨章节干扰）。用户已完成第二轮真实评测，6 题均在 Top 1 命中预期章节，Recall@3 为 6/6；其中跨章节题的 Top 1 正确落在“分布式/集群等高级主题”，说明相近的“数据库”词汇没有干扰首位结果。
- 当前决策：对于 54 KB 的阿里面试 Markdown，基础检索已满足当前基线，用户已先完成 6 题、再完成扩展 20 题的真实评测，两次 Recall@3 均为 100%。该结论不适用于当前 222 KB 的中医 Markdown：后者已出现明确召回不足，故仅恢复 MQE + RRF 的离线对照评测；HyDE、reranker 仍不实现，也不把 MQE 接入问答工作流。
- 为降低六题样本的偶然性，已新增 `data/evaluations/ali_interview_retrieval_extended.json`：保留原 6 题并扩充为 20 题，覆盖数据结构、Java 基础、Java 高级、数据库、操作系统、计算机网络与分布式/集群等高级主题。用户已执行通过，说明当前 54 KB Markdown 的题目覆盖评测没有发现 MISS；它不能替代大型文档的规模评测。
- `Happy-LLM-0727.md` 约 354 KB，但其标题结构不可信，不能作为结构可信大型文档的主评测对象。后续需要提供或选定一份有稳定 Markdown 标题层级的大型文档，并建立独立题集与 Chroma 集合；届时才能分析规模、章节数量和源结构对检索质量的影响。
- 用户已将 `data/markdown/4.辨太阳病脉证并治法中篇.md` 写入独立 Chroma 集合 `shanghan_solar_middle`：文件约 222 KB、116 个 Markdown 标题，标题切分得到 156 个块，稳定文档 ID 为 `doc_f1e2faaf48013cda`。用户决定暂不评测“上篇”，集中验证这一份较大文档。
- 已新增 `data/evaluations/shanghan_solar_middle_retrieval.json`：18 道人工标注题覆盖文档开头、中段和末段的不同条文、方名、症状与禁忌表述，待用户以 `shanghan_solar_middle` 集合执行 Recall@3 评测。题集仅用于评估文本检索定位，不可作为医疗诊断或用药依据。
- 用户已执行 18 题的大文档 Recall@3 评测，严格按“目标文件 + 目标条文”判断为 16/18（88.9%）。两题未进入 Top 3：`五一` 的麻黄汤证与 `五二` 的自衄条文；另有 `四七`、`一百二十四` 与 `一百三十二`虽在 Top 3 命中，但目标条文仅排在 Top 2，因此严格 Top 1 命中为 13/18。当前项目把 Recall@3 作为检索候选是否合格的主指标；严格 Top 1 只用于诊断排序和上下文顺序，不作为把 Top 3 送入模型前的否决条件。
- `五二` 的 Top 1 为相邻的 `五一`，其中也含有“衄乃解”的回答证据；这表明当前结果同时存在“相邻条文混淆”与“评价标注必须精确到条文”的边界问题。已新增 `data/evaluations/shanghan_solar_middle_diagnostic.json`，只保留两条 MISS 与三条目标排在 Top 2 的案例，待用户用 Top 10 检查正确条文的实际排名；在此之前不调整切分或引入检索增强。
- 用户已完成上述 Top 10 诊断：`四七`、`一百二十四`、`一百三十二` 均为目标排第 2 的排序问题；`五二` 排第 9，且 Top 1 的相邻 `五一` 仍包含“衄乃解”的可回答证据；`五一` 在 Top 10 外，是当前唯一已确认的基础召回不足案例。严格 Recall@10 为 4/5（80%）。
- 已新增 `data/evaluations/shanghan_solar_middle_mahuang_probe.json`：以三种不含具体条文编号的单目标问法探查 `五一` 是否对查询措辞敏感。用户已完成：贴近原文的问法将 `五一` 提升到 Top 5，压缩症状表达仍在 Top 10 外，只问麻黄汤证表现的问法将其排在 Top 4。这证明文档块存在，但基础单查询对措辞敏感且排序较弱。
- 后续决策：现有证据表明更贴近条文的补充查询可把 `五一` 带回候选集，已实现 MQE + RRF 的对照评测入口。下一步由用户在同一题集上运行对照；只有 RRF 明确提升命中或首位排序，才讨论是否接入工作流。若无提升，再检查 `五一` 所在分块内容与长度。
- 用户已完成 MQE + RRF 的真实对照：在 5 个边界题上，RRF 的 Recall@3 仍为 3/5（60%），与基础检索相同；扩大到 Top 5 也未召回 `五一` 与 `五二`。DeepSeek 生成的麻黄汤改写已非常贴近原文，但 RRF 仍使重复出现在多条查询中的泛化条文占据前列，未将仅在少数改写中出现的 `五一` 提升。
- 当前决策：不将 MQE + RRF 接入问答工作流。该实验否定了“仅增加改写并按 RRF 融合即可解决当前问题”的假设。下一次应保持模型、文档和题集不变，仅以独立 Chroma 集合比较更小的文本块配置（建议 500/75）与当前默认 1000/150 的 Recall@3；借此检验长块内的讲解文本是否稀释了条文的向量表示。
- 为执行该单变量实验，`DocumentIndexingAppConfig` 与 `python -m scripts.index_markdown` 已支持 `chunk_size` / `chunk_overlap`（命令行参数为 `--chunk-size` / `--chunk-overlap`）；它们只作用于新建索引，默认仍为 `1000/150`，现有网页上传和旧命令行为不变。`MarkdownChunkConfig` 会拒绝非整数、非正块大小、负重叠或“重叠不小于块大小”的非法组合。新增 `tests/test_application.py` 以离线替身验证该参数从应用组装层传至 `DocumentProcessor`，待用户执行。
- 下一次真实对照必须保留原集合 `shanghan_solar_middle` 不动（默认 `1000/150`、156 块、Recall@3 为 `16/18`、严格 Top 1 为 `13/18`），只新建集合 `shanghan_solar_middle_500`，以相同文档和嵌入模型索引 `500/75`。随后只运行同一份 18 题基础评测，不运行 MQE：`python -m scripts.evaluate_retrieval .\\data\\evaluations\\shanghan_solar_middle_retrieval.json --collection-name "shanghan_solar_middle_500" --k 3`。记录新集合块数、Recall@3、严格 Top 1 和每个 MISS，再与基线比较；不要把两个集合的结果混合解释。
- 用户已完成 `500/75` 的真实基础评测。检索输出中的块编号最大至 242，表明该独立集合共有 243 块；Recall@3 为 `17/18`（94.4%），较默认 `1000/150` 的 `16/18` 提升 1 题（+5.5 个百分点）。此前 `五一` 的麻黄汤证完全不在 Top 10，现已位于 Top 3。严格 Top 1 为 `14/18`，较基线 `13/18` 只提升 1 题：`四七`、`五一`、`一百零五`仍分别排在 Top 2、Top 3、Top 2，说明候选召回提升并未消除排序问题。
- 该对照同时把块大小从 `1000` 调为 `500`、重叠从 `150` 调为 `75`（比例仍为 15%），因此只能证明 `500/75` 这一**分块配置**优于基线，不能单独归因于“块更小”或“重叠更少”。
- 用户已完成 `shanghan_solar_middle_500` 的 5 题 Top 10 诊断，Recall@10 为 `5/5`；相较默认配置的 `4/5`，新增找回的是 `五一`（现为第 3）。`五二` 仍为第 9，与默认配置相同；它已进入候选集但首位被“衄家”相关的九四条占据，属于明确排序问题，而非新的切分无法召回。其 Top 3 的相邻 `五一` 含有“衄乃解”这一可回答证据，但这不等同于命中人工标注的目标条文。
- 下一轮继续保持文档、Embedding、题集与 Chroma 持久化路径不变，建立独立集合 `shanghan_solar_middle_500_150`，使用 `chunk_size=500`、`chunk_overlap=150`。它相对 `1000/150` 只改变块大小，可以检验本轮收益是否主要由缩短块造成；先运行完整 18 题 Recall@3，只有结果值得比较时再运行 5 题 Top 10 诊断。在这之前不引入 BM25、MQE 或重排。
- 用户已完成 `shanghan_solar_middle_500_150` 的完整 18 题评测：检索输出的最大块编号为 255，即 256 块；Recall@3 仍为 `17/18`（94.4%），严格 Top 1 仍为 `14/18`。它相对 `1000/150` 保持同样的 150 字符重叠，只改变块大小，且复现了 `500/75` 的提升，因此现有证据支持“将块大小降至 500”是这次 Recall@3 改善的主要原因。唯一 Recall@3 MISS 仍为 `五二`，其余三个非首位题仍是 `四七`（第 2）、`五一`（第 3）、`一百零五`（第 2）。
- 配置选择：`500/75` 与 `500/150` 的 Recall@3、严格 Top 1 和关键题排名相同，但前者只有 243 块、后者有 256 块；在当前文档与题集上，优先保留 `500/75` 作为后续混合检索对照集合，以减少约 5% 的向量条目和检索候选冗余。尚不把该值改为全项目默认值：它目前只在这一份 222 KB 文档上得到验证，54 KB 文档和其他来源还未做同样的回归比较。
- 分块实验到此结束。下一项若继续优化，应以 `shanghan_solar_middle_500` 为固定索引，增加不调用聊天模型的 BM25 词法检索并与现有向量结果做离线对照，重点验证 `五二`（目标已在第 9）及 `四七`、`五一`、`一百零五` 的首位排序；不得直接将 BM25 接入问答工作流，必须先建立单独评测入口与基线对照。
- 已新增 `app/bm25_retriever.py`：`ChineseBM25Retriever` 是只在内存中工作的标准 BM25 词法检索器，不依赖聊天模型、Embedding 或网络。中文分词不引入词典依赖，而是将每段汉字转为单字和相邻双字，并保留英文/数字连续词；因此同时保留“衄”与“自衄”、“无汗”、“浮紧”等可复查词项。该取舍适合当前小规模中文语料，但不能等同于通用的中文词典分词。
- `app/rag.py` 新增 `DocumentRAG.load_indexed_chunks()`：只读返回当前 Chroma 集合的全部正文和 metadata，并按 `document_id + chunk_index` 稳定排序；它不执行向量查询，也不写入或删除 Chroma。`scripts/evaluate_bm25_retrieval.py` 以此构建 BM25，复用既有题集、命中判定和报告格式，分数标签为 `bm25_score`。当前 `DocumentRAG` 的构造仍会创建本地 Embedding 客户端，但 BM25 路径不调用它生成向量。
- 已新增 `tests/test_bm25_retriever.py`：使用假 Chroma 返回值验证文本块只读加载、中文单字/双字词项、BM25 排序与空输入校验；待用户执行。BM25 尚未接入 `DocumentRAG.retrieve_with_scores()`、LangGraph、命令行问答或 Gradio，当前仅用于离线对照。
- 下一步由用户先在固定的 `shanghan_solar_middle_500`（243 块、500/75）集合上运行 BM25 的完整 18 题 Recall@3，再运行 5 题 Top 10 诊断。需要同时记录 Recall@3、严格 Top 1、五二排名和向量基线的同题差异；只有 BM25 对边界题有明确收益，才讨论下一轮“向量 + BM25”融合策略。
- 用户已完成上述 BM25 真实评测：在 243 块的 `shanghan_solar_middle_500` 上，18 题 Recall@3 为 `18/18`（100%），严格 Top 1 为 `17/18`，均优于向量检索的 `17/18` 与 `14/18`。5 题 Top 10 诊断同样为 `5/5`，并且 `四七`、`五一`、`五二`、`一百二十四`、`一百三十二`均在第 1；特别是 `五二` 从向量检索的第 9 升到第 1。BM25 的已知首位弱点是“一百一十三”：目标条文排第 2，而向量检索在第 1；因此两种检索信号仍有可验证的互补空间。
- 当前结论：中文单字加相邻双字的 BM25 对此类原文条文的精确词法匹配非常有效，值得进入**下一次离线融合实验**；但单一文档、18 个问题的结果不足以直接将 BM25 取代向量检索或接入问答工作流。下一步应固定同一集合，并以双路（向量排名 + BM25 排名）RRF 测试是否保留 BM25 的五二优势，同时恢复向量对一百一十三的首位优势。该双路 RRF 与此前失败的“多查询向量 RRF”不同，不能根据先前结论直接推断效果。
- 已新增 `app/hybrid_retriever.py`：`HybridRRFRetriever` 对同一问题分别取得向量与 BM25 的候选，各取 Top 10，按稳定的 `(document_id, chunk_index)` 去重，再累加 `1 / (rrf_k + rank)`（默认 `rrf_k=60`）。它只使用每一路内部的名次，不直接比较向量 distance 与 BM25 score；候选还保留 `vector` / `bm25` 的原始名次供代码侧复查。每一路若意外返回重复块会显式报错，而不是让该路为一个块重复加分。
- 已新增 `scripts/evaluate_hybrid_retrieval.py` 和 `tests/test_hybrid_retriever.py`，前者以 `shanghan_solar_middle_500` 的同一 243 个块建立 BM25、调用 Chroma 向量检索并输出 `hybrid_rrf_score`，后者用两路假候选验证共同出现的目标获得累计 RRF 分数和参数校验。两者均不写入 Chroma 或 SQLite、不调用聊天模型，当前待用户执行；融合结果未接入问答工作流。
- 用户已完成默认双路 RRF（两路各 Top 10、`rrf_k=60`）的真实评测：18 题 Recall@3 保持 `18/18`，与纯 BM25 相同；5 题 Top 10 诊断也为 `5/5`。它满足“将 Top 3 或 Top 5 文本块交给模型回答”的候选召回目标。严格 Top 1 为 `16/18`，低于纯 BM25 的 `17/18`，仅作为排序诊断记录：五一与五二从 BM25 的第 1 变为第 2，而一百一十三从 BM25 的第 2 恢复为第 1。
- 默认等权 RRF 的名次变化说明它更奖励“两路都较靠前”的候选：五一中四七略高于五一，五二中五一略高于五二。但目标条文均仍在最终 Top 3，因此这不是当前检索阶段的失败，也不应以此否定融合。此前把这一现象称为“RRF 退化”、并据严格 Top 1 否决融合的表述已撤回。
- 当前决策：纯 BM25 与默认双路 RRF 都已通过这份中医文档的 Recall@3 验证，尚不能仅凭严格 Top 1 在二者之间作产品选择。下一项评测应固定最终上下文长度（项目默认 `retrieve_k=5`，也可额外检查 Top 3），将两种方案检索到的上下文分别交给同一回答模型，按“回答是否使用正确条文、引用是否包含目标章节、是否出现上下文干扰”进行人工验收；这比继续调首位排名更贴近最终用户体验。跨领域的阿里面试题集仍可用于后续验证 BM25 的泛化性，但不作为当前融合方案的否决依据。
- 已新增 `DocumentRetriever` 协议：LangGraph 的检索节点和 `QuestionAnswerService` 不再依赖具体 `DocumentRAG` 类型，只要求实现 `retrieve(question, k)` 并返回 `list[Document]`。现有 `DocumentRAG` 的接口不变；`ChineseBM25Retriever` 与 `HybridRRFRetriever` 已补充同名适配方法，因此三种模式复用完全相同的 `retrieve -> generate` 工作流、提示词和上下文构建逻辑。
- 已新增 `app/answer_evaluation.py`、`scripts/evaluate_answer_generation.py` 与 `tests/test_answer_evaluation.py`。评测入口读取既有题集，选择 `bm25` 或 `hybrid`，对每题执行无记忆的真实工作流，打印人工核验所需的预期章节、模型回答、实际引用；`--show-context` 时还打印发送给模型的完整资料。它不传入 `MemoryStore` 或 `WorkingMemory`，故不写 SQLite；不写入或删除 Chroma，但会实际调用聊天模型生成回答。离线测试使用 `FakeListChatModel` 和假检索器验证上下文、回答和引用快照，待用户执行。
- 首次真实回答验收应固定为 5 题诊断集、`Top-K=3`、上下文上限 6000，分别运行 BM25 与默认双路 RRF；逐题核对模型是否给出与预期条文一致的结论、引用是否包含预期章节、以及其他 Top 3 条文是否把回答带偏。回答文本会因模型非确定性略有变化，不能仅按措辞逐字比较。若两者都能稳定答对，优先选择实现更简单的 BM25；若双路检索在 BM25 不稳定的题上显著更稳，再讨论将其接入问答产品。
- 已新增 `tests/test_retrieval_evaluation.py`：用假检索器验证题集读取、命中/MISS 判定和 Recall@K 报告格式；用户已执行通过。

建议先运行：

```powershell
python -m tests.test_retrieval_evaluation
python -m scripts.evaluate_retrieval .\data\evaluations\ali_interview_retrieval.json --collection-name "ali_interview_markdown" --k 3
```

记录每题的 Top-K 和最终 Recall@3；下一轮根据实际 MISS 的具体类型扩充题集或选择检索增强方案。

### 目录整理（2026-09-18）

- 根目录中仍在维护的 7 个离线回归测试已统一移入 `tests/`，以 `python -m tests.test_<模块>` 运行；它们均覆盖当前核心能力，不能视为无用测试删除。
- 命令行入口已统一移入 `scripts/`，以 `python -m scripts.<入口>` 运行；`web.py` 保留在根目录作为唯一的 Gradio 启动入口。
- 已删除与当前产品页面无关、只展示 Gradio 控件的旧 `demo.py`。旧 PDF 检查入口保留在 `scripts/inspect_document.py`，便于项目整体复测时使用。
- 新增 `README.md` 说明结构与常用运行命令。业务模块与数据目录保持为 `app/`、`data/`，不改变现有功能的导入边界。

### 检索器术语与目录重构（2026-09-20，已完成回归）

- 用户已完成首次真实回答验收：`tests.test_answer_evaluation` 通过；在 `shanghan_solar_middle_500` 的 5 题诊断集、`Top-K=3`、6000 字符上下文下，BM25 与默认双路 RRF 都生成了与目标条文一致的回答，且引用包含目标章节。此结论仅代表当前诊断集的完整“检索 → 上下文 → 生成”链路可用，不等同于医疗建议或跨文档泛化结论。
- 术语已明确：**RAG 是完整的检索增强生成流程**，由 `app/workflow.py` 的 `build_rag_graph()` 编排；向量、BM25、混合 RRF 是三种可替换的检索器实现，均通过 `retrieve(question, k)` 接入同一工作流。
- 新增 `app/retrievers/`：`base.py` 定义 `DocumentRetriever` 与带分数的 `ScoredDocumentRetriever` 协议；`chroma.py` 定义 `ChromaVectorRetriever`、索引摘要和删除结果；`bm25.py` 与 `hybrid.py` 分别承载 BM25 和双路 RRF 实现；`__init__.py` 作为统一导入入口。
- 原 `DocumentRAG` 已更名为 `ChromaVectorRetriever`，以说明它的实际职责是 Chroma 向量索引/检索，而不是完整 RAG。`app/application.py`、`app/indexing_service.py`、评测脚本和离线替身均已改为使用新名称；`DocumentIndexingService` 的注入字段同步由 `rag` 改为 `vector_retriever`。
- `DocumentRetriever` 已从 `app/workflow.py` 移至 `app/retrievers/base.py`，使工作流与问答服务只依赖稳定的检索接口；`MultiQueryRetriever` 也改为显式依赖带分数的向量检索接口。
- 用户已完成全部受影响离线回归测试。因项目内已无旧导入路径，`app/rag.py`、`app/bm25_retriever.py` 与 `app/hybrid_retriever.py` 三个兼容层已正式删除；后续代码只能从 `app.retrievers` 导入检索器。
- 本轮只迁移模块、类型名称和依赖注入变量；没有修改 Chroma 集合、Embedding、BM25 参数、RRF 公式、Top-K、提示词、LangGraph 节点顺序、SQLite 或 Gradio 逻辑。

### 领域目录整理：第一轮记忆与学习（2026-09-20，已完成回归）

- `app/memory.py` 已拆为 `app/memory/` 包：`models.py` 只定义情景、概念、笔记、感知、进度和工作记忆轮次等不可变数据对象；`store.py` 只保留 `MemoryStore` 的 SQLite 建表、读写、序列化与进度统计；`working.py` 只保留会话内的 FIFO `WorkingMemory`。`app.memory` 作为新包的公开导入入口，不再是旧的单文件模块。
- `app/learning_support.py` 与 `app/learning_service.py` 已迁入 `app/learning/support.py` 和 `app/learning/service.py`；前者负责无状态建议规则和报告导出，后者负责组合 `MemoryStore` 与学习用例。`app.learning` 是学习领域的公开导入入口。
- 应用组装、索引服务、Gradio 适配、学习命令行和相关离线测试均已改为从新包导入；记忆和学习的数据库表、JSON 格式、公开类名及业务规则未修改。用户已完成受影响离线回归，可以进入第二轮文档与检索目录整理。

### 领域目录整理：第二轮文档与检索（2026-09-20，已完成回归）

- `app/document_processor.py` 与 `app/indexing_service.py` 已迁入 `app/documents/`：`processor.py` 保留 Markdown/PDF 文本处理与分块配置，`indexing_service.py` 保留索引、文档目录和删除的应用服务；`app.documents` 是这两个职责的唯一公开导入入口。
- 原本分散在根目录的检索评测、查询扩展和多查询检索已迁入 `app/retrieval/` 下的 `evaluation.py`、`query_expansion.py`、`multi_query.py`。`app.retrieval` 统一导出它们的公共类型和函数。
- 三种可插拔检索器已由 `app/retrievers/` 迁入 `app/retrieval/retrievers/`：`base.py` 定义协议，`chroma.py`、`bm25.py`、`hybrid.py` 分别提供向量、BM25 和双路 RRF 实现。原目录及其中缓存已删除，不保留兼容转发模块。
- 应用组装、索引服务、工作流、问答服务、Gradio 适配、回答评测、命令行脚本和所有受影响离线测试均已改为使用新路径；本轮没有变更分块参数、Chroma 集合、Embedding、BM25 参数、RRF 公式、Top-K、提示词、LangGraph 节点顺序、SQLite 或 Gradio 业务逻辑。用户已完成受影响离线回归，可以进入第三轮问答与界面目录整理。

### 领域目录整理：第三轮问答与界面（2026-09-20，已完成回归）

- `app/workflow.py`、`app/question_service.py` 与 `app/answer_evaluation.py` 已分别迁入 `app/qa/workflow.py`、`app/qa/service.py` 与 `app/qa/evaluation.py`。它们对应“RAG 图编排”“问答服务调用边界”“无记忆回答验收”三层职责；`app.qa` 统一导出它们的公共类型、构造函数和评测函数。
- `app/web.py` 的 Gradio 会话管理、上传、问答和学习中心事件适配已迁入 `app/ui/web.py`。根目录 `web.py` 不再包含页面实现，只保留导入 `create_demo()` 并启动 Gradio 的唯一入口，因此原有启动命令 `python web.py` 保持不变。
- 应用组装、问答脚本、回答验收脚本和所有受影响离线测试均改为新路径；原根目录模块已删除，不保留兼容转发层。本轮没有修改检索器选择、分块配置、模型、提示词、LangGraph 节点、SQLite 读写、Gradio 组件或事件绑定逻辑。用户已完成全部受影响离线回归，三轮领域目录整理至此结束。

### 问答检索器组装（2026-09-20，已完成回归）

- `QuestionAnswerAppConfig` 新增 `retriever_mode`，允许值为 `vector`、`bm25`、`hybrid`，默认仍为 `vector`。新增 `create_question_answer_retriever()`：先连接指定 Chroma 集合，向量模式直接返回 Chroma 检索器；BM25 模式只读加载该集合的已索引文本块建立内存词法索引；混合模式复用同一向量检索器和 BM25，以已验证的默认 RRF 参数组装融合检索器。
- 三个分支都输出同一 `DocumentRetriever` 协议，`QuestionAnswerService`、LangGraph、上下文构建和记忆链路不需要新增条件分支。该改动不重新切分、向量化或写入 Chroma；默认页面行为保持向量检索不变。
- `scripts/ask.py` 已新增 `--retriever-mode vector|bm25|hybrid` 参数，便于在不修改代码的情况下进行真实问答验收。`tests/test_application.py` 的替身测试已通过，验证三种组装路径、Chroma 参数传递和非法模式拒绝。
- 用户已在 `shanghan_solar_middle_500` 上以同一道麻黄汤证问题完成真实问答：BM25 和 hybrid 均回答“麻黄汤”，引用均包含目标“五一”条文。BM25 将目标置于资料 1，hybrid 置于资料 2；两种上下文均未将回答带偏。两次命令分别写入情景记忆 ID 5、6，符合命令行问答默认启用记忆的设计。
- 当前结论：检索器可替换组装已通过离线与单题真实验收。该结果不足以将产品默认值从 `vector` 自动改为 BM25 或 hybrid；默认值继续保持 `vector`，下一步若要改变产品默认或加入页面选择器，应先由用户明确选择目标策略，或以多题、跨文档真实问答比较作为依据。

### Gradio 检索模式选择与页面启动修复（2026-09-20，代码待用户回归）

- 纠正此前目录整理遗漏：根目录 `web.py` 已经是启动入口，但当时 `app/ui/web.py` 未包含 `create_demo()`，导致启动入口无法导入页面构建函数；此前离线测试只覆盖了界面适配器，未覆盖此启动边界。
- 完整的三标签页 Gradio 页面现已恢复至 `app/ui/web.py:create_demo()`：文档库保留上传、索引、目录与删除；问答保留答案、引用和新对话；学习中心保留进度、笔记、概念和报告。根目录 `web.py` 仍只负责调用该函数并启动，命令保持为 `python web.py`。
- 页面顶部新增“检索模式”下拉框：`vector`、`bm25`、`hybrid`。它只在问答提交时传入 `QuestionAnswerAppConfig`，不影响上传和索引；切换集合或检索模式时，同一浏览器会话会创建新的问答服务，故不会混用不同策略的工作记忆，SQLite 情景记忆仍保留。
- `tests/test_web.py` 已扩展为验证模式配置、非法值拒绝、模式切换导致服务重建，以及 `create_demo` 可导入。待用户运行离线测试，并启动页面完成真实界面验收。
- 用户完成页面启动后的真实试用：在 `ali_interview_markdown` 上初次切换检索模式时，向量与 hybrid 曾同时出现 Chroma 的 `Error creating hnsw segment reader: Nothing found on disk`，而 BM25 正常。SQLite 中该集合的 36 个文本块仍完整存在；尚未删除、重建或修改任何集合。完全停止并重启 Gradio 后，用户多次切换三种策略并重复提问均恢复正常，未能复现故障。因此当前将其记录为单一进程内的临时 HNSW 读取器状态异常，而非持久化索引损坏或已证实的模式切换缺陷；不重建集合、不修改默认策略。若以后可稳定复现，应同时保存终端完整堆栈、集合名、模式切换顺序与 Chroma 版本后再处理。

### 当前完成度与可继续完善项（2026-09-27）

- 当前核心闭环已具备：原生 Markdown 的上传、切分、索引与 Chroma 持久化；向量、BM25、混合 RRF 三种可切换检索；LangGraph 问答和引用；工作记忆、情景记忆、语义记忆、感知记忆的基础存储；学习笔记、进度、建议、报告；以及 Gradio 的文档库、问答、学习中心三标签页。页面检索模式已完成真实试用。此前短暂的 HNSW 读取器异常在重启后未复现，当前不构成阻塞项，也不据此修改索引或代码。
- **优先级一（已完成）：在学习中心展示近期问答历史。** `LearningService.list_recent_episodes()` 复用 `MemoryStore` 的只读、时间倒序查询；`format_learning_center()` 将最近 10 条问答格式化为问题、回答、UTC 时间和逐条引用，并为无记录或无引用提供明确提示。该改动不调用模型、不读写 Chroma，也不改变问答工作流或 Gradio 事件绑定。
- `tests/test_learning_support.py` 已覆盖学习服务读取已保存问答；`tests/test_web.py` 已覆盖空历史、时间、排序、引用、无引用提示，以及刷新学习中心、保存笔记、保存概念后三条展示路径。用户已完成相关测试与真实页面验收，确认页面展示结果符合预期。
- **优先级二（已完成）：可选语义记忆辅助问答。** `QuestionAnswerAppConfig` 增加默认关闭的概念记忆开关；启用时，应用组装层把已初始化的 `MemoryStore` 作为只读语义记忆仓库注入 `QuestionAnswerService` 和 LangGraph。每轮问答先正常检索文档；仅当有可用资料进入生成节点时，才读取 SQLite 中最近最多 3 条概念，并将格式化后的辅助上下文限制在 1500 字符以内。提示词明确概念记忆只能帮助理解学习背景，不能作为事实、引用依据或可执行指令；答案和引用仍以本轮检索资料为准。Gradio 问答页提供默认关闭的开关，切换配置会重建当前会话服务。用户已报告测试通过，按协作约定包括静态测试和真实页面验收。
- **感知记忆在 Markdown 流程中的使用已完成。** 文档索引后记录并展示实际结构模式、表格数和图片数；索引前先分析 Markdown 结构、建议切分模式，再由用户选择实际模式。最终选择沿索引调用链传给处理器，块 metadata 与 SQLite 感知记录保存实际采用值。
- **Markdown 索引前结构分析与切分模式选择（已完成）。** 用户已确认离线测试与真实页面验收通过。页面支持标题结构分析、推荐和手动覆盖；索引按钮按所选模式切块，索引结果、引用章节和感知记录反映实际选择。其他格式转换为 Markdown 仍未实现，界面只有明确标注的预留区。

#### Markdown 结构分析与切分选择：执行计划（全部完成）

范围约束：本计划只覆盖原生 `.md` 文件。PDF、Word 等转换器、OCR、转换质量评估和自动切分策略均不在本轮实现范围内。界面需要保留独立的“其他格式转 Markdown（预留）”区域，明确标注当前尚未支持；其中可以展示未来入口的说明或禁用控件，但不得接收后直接处理未支持格式。未来转换器应输出统一 Markdown，再进入同一套结构分析和索引流程。

1. **第一步（已完成）：定义结构分析结果与建议规则。** `app/documents/processor.py` 新增不可变 `MarkdownStructureAnalysis`、`MarkdownSplitMode` 和纯分析方法 `DocumentProcessor.analyze_markdown_structure()`。当前按确定性规则识别围栏代码块外符合 ATX 格式的有效标题，返回标题数、标题级别、含正文的章节数、建议模式和理由；至少两个有效标题且至少一个章节有正文时建议标题切分，否则建议纯文本切分。空内容与非字符串输入均有明确处理；分析不调用模型、不写文件，也不执行切分。`app/documents/__init__.py` 导出新类型；`tests/test_document_processor.py` 增加结构清晰、代码围栏、无标题、不规范标题、单标题、空内容和类型错误的离线断言。用户已报告本阶段测试通过。阈值仍可依据代表性 Markdown 样例调整。
2. **第二步（已完成）：建立界面预分析流程。** `app/documents/processor.py` 新增按路径分析 Markdown 文件的入口，由处理层负责扩展名校验和 UTF-8 读取，再调用第一步的纯文本分析器。`app/ui/web.py` 新增上传 Markdown 分析适配器和展示格式化函数，文件选择变化时触发分析，页面显示有效标题数/级别、含正文章节数、建议模式和理由；Radio 默认选中分析建议，并允许用户覆盖。文档库增加独立的“其他格式转 Markdown（预留）”说明区域，明确 PDF、Word 等尚未支持。未上传、文件不存在、格式不支持、空内容和读取失败均有相应反馈。`tests/test_web.py` 增加分析适配器与推荐值测试，并构建 Gradio Demo 检查页面组件和事件可组装；`tests/test_document_processor.py` 补充文件入口覆盖。用户已确认相关测试与真实页面验收通过。当前所选模式尚未传给索引服务，这是第三步的范围；索引在第三步完成前仍按原行为执行。
3. **第三步（已完成）：将用户选择传入索引服务。** `app/ui/web.py` 将 Radio 加入索引按钮输入，并把值经 `index_uploaded_markdown()` 传给索引服务；页面适配器校验模式且默认标题切分。`DocumentIndexingService.index_uploaded_markdown()` 和 `index_markdown()` 显式接收 `MarkdownSplitMode`，默认值保持 `markdown_headings`，并在暂存上传副本前拒绝无效模式。`DocumentProcessor.process_markdown_file()` 与 `split_markdown()` 使用同一模式值，实际模式直接写入文本块 metadata；PDF 处理仍显式使用 `plain_text`，不改变其既有行为。`scripts/index_markdown.py` 在命令行边界把 `--plain-text` 转换为模式值，保持原命令选项有效。`tests/test_web.py`、`tests/test_indexing_service.py` 和 `tests/test_document_processor.py` 已扩展两种模式传递、默认值和无效模式断言；用户已确认测试通过。
4. **第四步（已完成）：真实页面验收并收尾。** 用户已完成真实页面验收，确认页面推荐、手动覆盖、实际索引模式及文档感知结果符合预期，Markdown 切分模式选择功能闭环完成。

架构边界：Gradio 只负责预览分析、让用户选择并显示状态；`DocumentIndexingService` 负责把已选模式传到处理器并协调索引与记忆记录；`DocumentProcessor` 负责 Markdown 结构分析和按指定模式切分；Chroma 继续只保存切分后的文本块。结构分析的推荐结果与用户最后选用的模式是两个概念，持久化的 `structure_mode` 必须代表实际使用值。转换占位区未来通过转换层产出 Markdown，不让 PDF 等格式分支渗入切分器或 Chroma 检索器。

- **下一优先级：学习记忆整合与选择性遗忘。** 项目已有笔记、进度、建议与 JSON 报告；原功能范围中的“把长期历史归纳为更紧凑记忆、按时间或价值清理低价值记录”尚未实现。开始实现前先定义保留规则、可恢复性和用户可见的验收方式；不得直接删除现有 SQLite 历史。
- **按需开展：PDF 与检索增强。** 结构可信的原生 Markdown 已完成检索验证；结构混乱 PDF 的转换质量、标题可信度和检索效果增强仍按既定策略暂缓。MQE、HyDE、重排器也未接入产品主链路：只有未来在某一类真实文档的固定题集上出现明确 Recall@K 或回答质量问题，才以控制变量评测决定是否引入，不能为了功能数量而预先接入。
- **运行稳定性观察。** 若 HNSW 错误以后可稳定复现，再保留终端完整堆栈、集合名、操作/切换顺序和 Chroma 版本进行定位；在只有一次、重启后恢复的证据下，不重建集合，也不增加无依据的重试或修复逻辑。

## 10. 后续优化与打磨候选（主线完成后再评估）

本章节只记录不影响当前主线功能、可在整体流程完成后再评估的体验增强想法。这里的条目不是当前待办，不改变现有的架构、优先级或编程路径；只有主线完成后，由用户明确选择某项并定义验收方式，才进入实现。

### 概念复习题的可配置化

- 当前概念复习清单使用固定的 `self_test_question` 模板，目的是先稳定验证“读取语义记忆 → 生成复习项 → 页面展示”的闭环，不依赖模型，也不改变 SQLite 结构。
- 后续可先提供用户选择的复习模板，例如“解释定义”“举例说明”“比较相近概念”“联系实际场景”。该层只需增加界面或服务配置，不必持久化新数据。
- 若用户希望为每个概念保存专属复习题，需先设计 `SemanticConcept` 的新增字段或独立复习题表、迁移策略与回读验收，不能直接修改现有历史数据。
- 模型辅助生成复习题应作为用户主动触发的可选能力；生成内容只能是学习建议，不能被当作问答事实来源。

## 11. 教学与修改方式

- 用户已授权 Codex 直接修改代码。
- 当前每轮实现量可约为最初小步骤的两倍，但仍只围绕一个可完整验证的主题，不一次跨越大量模块。
- 修改前说明当前函数/类解决的问题、输入输出、所属模块和设计理由。
- 由 Codex 直接修改，然后读取实际文件、运行最小检查，再向用户解释关键代码。
- 若实验否定了先前假设，要明确修正结论并记录。
