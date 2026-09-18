# 智能文档问答助手：学习与开发交接

更新日期：2026-09-15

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
- `app/multi_query_retriever.py`：已实现原始查询与扩展查询的检索、按 `(document_id, chunk_index)` 去重、保留最小 distance 和最终截断。
- `RetrievalCandidate` dataclass 已加入，但尚未接入现有方法；RRF 尚未实现。
- 曾使用独立手工脚本验证查询扩展和 MQE 候选结果；由于该优化路线已暂停，脚本已清理，历史实验结论保留在本文档。

### `app/memory.py`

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

### `app/learning_support.py`

- 已新增不可变的 `LearningSuggestion`，使用标题、产生原因和可执行下一步表达建议。
- `build_learning_suggestions()` 是不访问数据库和模型的纯函数：根据 `LearningProgress` 识别文档、问答、笔记、概念四个学习环节中尚未形成记录的部分；基础闭环完整时建议复习。当前代码待用户执行离线测试验证。
- 已新增 `write_learning_report()`：接收进度快照，生成包含格式版本、UTC 生成时间、统计数量和建议的 UTF-8 JSON 文件。报告版本已升级为 2，可受限导出最近笔记、问答情景和概念记录；每类记录由 `record_limit` 再次截断。当前代码待用户执行离线测试验证。

### `app/learning_service.py`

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
- 已删除 `test_query_expansion.py` 与 `test_multi_query_retriever.py`：对应当前明确暂停的 MQE 优化路线；恢复该路线时再按当时的高质量输入重建验证。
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
- HyDE、RRF、reranker 和 PDF 增强处理仍未实现，并按当前决策延期到整体闭环完成后的检索复测阶段。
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
- 已新增 `data/evaluations/ali_interview_retrieval.json`：三道已知章节题构成第一份基线题集；后续应补充同义改写、相近概念和跨章节题，而不是只保留已知成功题。
- 已新增 `test_retrieval_evaluation.py`：用假检索器验证题集读取、命中/MISS 判定和 Recall@K 报告格式，待用户执行。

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

## 10. 教学与修改方式

- 用户已授权 Codex 直接修改代码。
- 当前每轮实现量可约为最初小步骤的两倍，但仍只围绕一个可完整验证的主题，不一次跨越大量模块。
- 修改前说明当前函数/类解决的问题、输入输出、所属模块和设计理由。
- 由 Codex 直接修改，然后读取实际文件、运行最小检查，再向用户解释关键代码。
- 若实验否定了先前假设，要明确修正结论并记录。
