# 智能文档问答助手：学习与开发交接

更新日期：2026-09-11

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
- API Key 和 Base URL 均从 `.env` 读取。不要读取或展示 `.env` 密钥。

### `app/document_processor.py`

- 已完成 PDF 验证、MarkItDown 转换、Markdown 保存、内容哈希文档 ID 和分块 metadata。
- MarkItDown 结果增加了 `unicodedata.normalize("NFKC", markdown)`，能修复部分 PDF 兼容字符，但仍有少量异常字形。
- 通过 `use_markdown_headings` 显式选择标题切分或纯文本降级；当前 PDF 使用默认 `False`。
- 默认分块恢复为 `chunk_size=1000`、`chunk_overlap=150`。
- 待清理小问题：空分块错误信息仍应从“MarkItDown 没有……”改为“Markdown 中没有……”。

### `app/rag.py`

- 已移除 `PyPDFLoader` 和内部分块器，`DocumentRAG` 只接收 `DocumentProcessor` 产生的 `list[Document]`。
- `index_documents()` 使用 `document_id + chunk_index` 生成稳定 Chroma ID。
- 重新索引前先按 `document_id` 删除旧块，避免分块配置变更后留下多余块。
- 已实现 `retrieve()`、`retrieve_with_scores()` 和 `as_retriever()`。

### MQE 原型

- `app/query_expansion.py`：`MultiQueryExpander.expand()` 使用聊天模型生成固定数量的 JSON 查询，并校验类型、数量和重复项。
- `app/multi_query_retriever.py`：已实现原始查询与扩展查询的检索、按 `(document_id, chunk_index)` 去重、保留最小 distance 和最终截断。
- `RetrievalCandidate` dataclass 已加入，但尚未接入现有方法；RRF 尚未实现。
- `test_query_expansion.py` 与 `test_multi_query_retriever.py` 已可手工验证查询扩展和 MQE 候选结果。

### `app/workflow.py`

- 已定义 `RAGState`，当前字段包括 `question`、`documents`、`context`、`answer` 和 `citations`。
- 已定义结构化引用 `Citation`，保存来源文件、章节路径和文本块编号。
- `build_context()` 会把检索文档转换为带 `[资料编号]` 的长度受控上下文，并保证引用顺序与资料编号一致。
- `create_retrieve_node()` 使用工厂函数把 `DocumentRAG` 和 `k` 注入检索节点。
- `create_generate_node()` 使用工厂函数把聊天模型和上下文长度注入生成节点；没有可用上下文时直接返回固定提示，不调用模型。
- `build_rag_graph()` 已将工作流连接并编译为：

```text
START -> retrieve -> generate -> END
```

- 节点工厂的返回类型使用内部 `Protocol` 表达，解决普通 `Callable` 丢失 `state` 参数名后与新版 LangGraph `StateNode` 协议不兼容的静态类型提示。

### `test_workflow.py`

- 使用手工构造的高质量 `Document`、`FakeDocumentRAG` 和 LangChain `FakeListChatModel` 完成离线工作流测试。
- 测试不访问 Chroma、Embedding、DeepSeek 或当前 PDF，专门验证节点连线、参数传递、状态合并、上下文编号和引用生成。

## 5. 已完成的实际验证

- `Happy-LLM-0727.pdf` 可成功转换并保存为 `data/markdown/Happy-LLM-0727.md`。
- 默认分块产生 301 个文本块，可写入并持久化到 Chroma。
- 同一分块使用自身完整正文查询时，能找回自身：`chunk 36 -> chunk 36`，distance 约为 `0.0001`，说明索引和查询处于同一向量空间。
- 分块从 301 临时改为 787 后再恢复 301，验证了按 `document_id` 删除并重建可清理旧分块。
- DeepSeek 可在约 2.7 秒内完成 3 个 MQE 查询生成及多路检索。
- 最小 LangGraph 已使用假检索器和假聊天模型完整执行，最终状态能正确得到 `documents`、`context`、`answer` 和 `citations`。
- `test_workflow.py` 的全部断言已通过，证明当前工作流编排不依赖真实检索质量和外部模型服务。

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

当前不继续针对这份 PDF 优化检索，也暂不实现 RRF、HyDE、reranker 或 PDF 增强清洗。将已实现的 `DocumentRAG.retrieve()` 视为可用基础接口，先完成整体闭环。

项目整体完成后：

1. 优先换用标题结构可信的原生 Markdown，或更高质量的 PDF 转换/OCR 结果。
2. 重新验证基础向量检索、分块和引用 metadata。
3. 若仍需要，再接续 RRF、HyDE、reranker、代码/正文分离与 PDF 质量评估。

## 7. 当前学习进度

- 阶段一文档处理基础版完成。
- 阶段二向量索引与基础检索完成。
- MQE 查询生成和候选合并原型已完成，质量优化暂停。
- 阶段三最小 LangGraph 问答工作流完成，已通过离线测试。
- HyDE、RRF、reranker 和 PDF 增强处理仍未实现，并按当前决策延期到整体闭环完成后的检索复测阶段。
- 已理解：分块 metadata、稳定 ID、删除重建、Top K、向量 distance、自检查询、多查询扩展、去重、跨查询分数可比性、TypedDict 图状态、局部状态更新、节点工厂、闭包、Protocol、节点连线和图编译。

## 8. 后续功能模块路线图

以下顺序是当前已经确定的开发路线。继续遵守小步骤原则，每次只实现并验证其中一个边界明确的目标。

### 阶段四：多层次记忆

#### 4.1 记忆数据结构与 SQLite 基础

- 新建记忆模块，先定义记忆记录的数据边界，再实现 SQLite 连接与建表。
- SQLite 负责事件、笔记、统计和关系等结构化数据；需要语义检索的内容后续可再接入 Chroma。
- 数据库路径、连接生命周期、时间格式和 JSON 字段序列化需要集中管理，避免散落在节点和界面代码中。

#### 4.2 情景记忆

- 保存上传文档、提出问题、生成回答和记录笔记等带时间的事件。
- 第一条落地链路优先保存一次问答的 `question`、`answer`、`citations` 和创建时间。
- 为工作流增加 `save_episode` 节点，初始结构计划为：

```text
START -> retrieve -> generate -> save_episode -> END
```

#### 4.3 工作记忆

- 管理当前会话、当前文档、最近问题和临时学习任务。
- 当前 `RAGState` 已承担单次运行的工作状态；后续再扩展会话级字段，并根据实际需要接入 LangGraph checkpoint，不提前引入复杂持久化。

#### 4.4 语义记忆

- 保存已经学习的概念、概念总结和用户自己的理解。
- 先实现结构化增删查，再根据“是否需要按语义找回概念”的实际需求决定是否同步写入 Chroma。

#### 4.5 感知记忆

- 保存文档格式、大小、结构模式、表格、图片以及处理质量等文档特征。
- 这些信息用于展示文档状态、解释处理结果，并为后续选择转换或切分策略提供依据。

### 阶段五：记忆与问答工作流整合

- 在问答图中加入必要的记忆读取和写入节点。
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

## 9. 紧接着要做的下一小步

下一个模块从情景记忆开始，但不一次完成数据库和图节点。下一轮只做：

1. 新建 `app/memory.py`。
2. 定义一条情景记忆记录的数据结构和字段含义。
3. 暂不连接 SQLite，也暂不修改 LangGraph，先验证数据边界是否合理。

## 10. 教学与修改方式

- 用户已授权 Codex 直接修改代码。
- 每轮只实现一个可验证的小目标，不一次跨越多个模块。
- 修改前说明当前函数/类解决的问题、输入输出、所属模块和设计理由。
- 由 Codex 直接修改，然后读取实际文件、运行最小检查，再向用户解释关键代码。
- 若实验否定了先前假设，要明确修正结论并记录。
