# 智能文档问答助手：学习与开发交接

更新日期：2026-09-08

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

已完成模型适配层：

- `get_chat_model()`：使用 OpenRouter，当前模型为 `nvidia/nemotron-3-ultra-550b-a55b:free`。
- `get_embeddings()`：使用 SiliconFlow 的 OpenAI 兼容接口，当前模型为 `BAAI/bge-m3`。
- 从 `.env` 读取 API Key 和 Base URL。

不要在交接文档或聊天中读取、复制 `.env` 的密钥。

### `app/document_processor.py`

文档处理层的基础版本已经完成：

- `_validate_pdf()`：验证文件存在且扩展名为 PDF。
- `convert_pdf_to_markdown()`：通过 `MarkItDown.convert_local()` 转换本地 PDF。
- `save_markdown()`：将中间 Markdown 保存至 `data/markdown/`，便于人工检查。
- `_document_id()`：根据 PDF 内容的 SHA-256 前 16 位生成稳定文档 ID。
- `split_markdown()`：通过 `use_markdown_headings` 显式决定是否信任 Markdown 标题，然后用 `RecursiveCharacterTextSplitter` 控制文本块长度。
- 文本块 metadata 已包含：`document_id`、`source_file`、`source_path`、`section_path`、`section_title`、`content_type`、`chunk_index`、`structure_mode`。

当前默认：`use_markdown_headings=False`。`process_pdf()` 依赖这个默认值，尚未显式传参。

一个待清理的小问题：`chunks` 为空时当前错误信息为“MarkItDown 没有可用于检索的正文内容”，更准确的写法是“Markdown 中没有可用于检索的正文内容”。

### `app/rag.py`

这是最初的基础示例，尚未与新的文档处理层对接：

- 仍使用 `PyPDFLoader` 直接读取 PDF。
- 在内部创建 `RecursiveCharacterTextSplitter`。
- 使用 Chroma 建库和检索。
- 重复上传会产生重复索引。

下一阶段需要重构此文件，使它接收 `DocumentProcessor` 产生的 `list[Document]`，而不再自行读取和切分 PDF。

### 辅助文件

- `inspect_document.py`：检查 PDF 转换、Markdown 保存和前五个文本块。
- `test_rag.py`：旧基础 RAG 的手工测试脚本，当前不作为下一步重点。
- `requirements.txt`：已有 LangChain、Chroma、MarkItDown PDF extra、pypdf 和 python-dotenv 等依赖。

## 5. 已完成的实际验证

已在项目虚拟环境中运行：

```powershell
python inspect_document.py "data\uploads\Happy-LLM-0727.pdf"
```

最初因只安装了 MarkItDown 核心包、缺少 PDF extra 而失败；安装 `markitdown[pdf]` 后转换成功。生成文件：

```text
data/markdown/Happy-LLM-0727.md
```

## 6. 已发现的关键问题与决策

### MarkItDown 的 PDF 标题不可靠

`Happy-LLM-0727.md` 没有正确恢复原 PDF 的视觉标题。一些 Python 代码注释被输出为行首 `# `，例如：

```markdown
# 获取键向量的维度
# 计算Q与K的内积并除以根号dk
# Softmax
```

如果直接使用 `MarkdownHeaderTextSplitter`，这些代码注释会被错误地当作一级标题，造成错误 metadata 和碎片化分块。

因此决定：

- 不通过“是否存在 `#`”自动判断标题是否可信。
- 由调用方通过 `use_markdown_headings` 显式决定。
- 当前 PDF 使用 `False`，以纯文本方式进入递归切分。
- 对可信的原生 Markdown，未来可以传入 `True`。

这意味着当前 PDF 可以正常切分和检索，但章节路径会回退为“无标题正文”。

### PDF 增强处理尚未实现

只讨论了思路，没有写代码：

- 识别文字型、扫描型和复杂布局 PDF。
- 根据字号、粗体、位置恢复标题。
- 恢复代码围栏，避免代码注释被识别为标题。
- 清理重复页眉页脚、乱码和重复字符。
- 处理双栏阅读顺序、表格和 OCR。
- 给转换结果做质量评估并选择降级方式。

该部分可在基础问答闭环完成后实现，以免偏离 LangChain/LangGraph 学习重点。

## 7. 当前学习进度

目前处于“阶段一：文档处理”的末尾。

已经理解并实践：

- 为什么将模型初始化、文档处理和向量存储分层。
- LangChain `Document` 的 `page_content` 与 `metadata`。
- 标题切分和长度切分解决不同问题。
- `split_documents()` 能继承上一阶段的 metadata。
- 框架只能按语法工作，无法保证输入语义正确。
- 为什么需要显式信任策略和安全降级。
- 如何从 traceback 底部向上定位依赖错误。

尚未进入 LangGraph。不要把当前项目描述为“已经实现 LangGraph 工作流”。

## 8. 下一步

下一步是重构 `app/rag.py`，把文档处理与向量索引正式对接。建议继续按小步骤教学：

1. 先定义 `DocumentRAG` 的职责、输入和输出。
2. 删除 `rag.py` 中的 `PyPDFLoader` 和内部文本切分器。
3. 实现 `index_documents(documents: list[Document]) -> int`。
4. 使用 `document_id + chunk_index` 生成稳定的 Chroma ID。
5. 处理同一文档重复上传，避免重复索引。
6. 保留基础 `retrieve()`。
7. 增加 `retrieve_with_scores()`，为引用展示、MQE 和 HyDE 的候选合并做准备。
8. 用处理后的 Happy-LLM 文本块完成一次索引和检索验证。

完成向量索引层后，再构建最小 LangGraph：

```text
retrieve 节点 → generate 节点
```

之后逐步加入 MQE、HyDE 和记忆节点。

## 9. 教学节奏

继续任务时，不要直接给出完整重构结果。每个函数按以下顺序教学：

1. 这个函数解决什么问题。
2. 输入和输出是什么。
3. 为什么把它放在当前模块。
4. 将功能拆成若干小步骤。
5. 一次给出一小段代码，并逐行解释。
6. 由学习者修改文件。
7. 读取修改后的代码进行检查。
8. 运行最小验证并解释结果。

