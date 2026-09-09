# 项目协作说明

本项目用于学习如何使用 LangChain 和 LangGraph 重建 Datawhale Hello-Agents 教程第 8.4 节的“智能文档问答助手”。目标是保留教程 demo 的主要功能，同时让学习者理解项目设计、代码职责和实现过程，不以快速生成完整成品为首要目标。

## 协作方式

- 默认使用中文交流。
- 采用教师式、渐进式教学：先说明当前函数解决什么问题，再定义输入输出，拆解实现步骤，逐段给出代码，并解释关键代码的作用和设计原因。
- 除非用户明确要求代为修改，否则不要直接编辑业务代码。让用户亲自完成每一小步，之后读取并检查其实现。
- 不要一次性给出整个 demo。每轮聚焦一个可验证的小目标，并说明该目标在整体架构中的位置。
- 用户提出疑问时，优先解释事实、边界和取舍；如果之前的建议不准确，应明确纠正。
- 修改项目前先阅读 `PROJECT_HANDOFF.md`，以其中记录的当前代码状态和下一步为准；再读取相关源码确认状态没有变化。
- 不要读取或展示 `.env` 中的密钥。

## 技术范围

- 聊天模型：OpenRouter，由 `app/models.py:get_chat_model()` 提供。
- Embedding：OpenAI 兼容接口（当前为 SiliconFlow），由 `app/models.py:get_embeddings()` 提供。
- 文档转换：MarkItDown。
- 文本切分：LangChain `MarkdownHeaderTextSplitter` 与 `RecursiveCharacterTextSplitter`，但只有在标题结构可信时才启用标题切分。
- 向量存储：本地 Chroma。
- 工作流：LangGraph。
- 长期结构化数据：计划使用 SQLite。
- Web 界面：最后接入 Gradio。

## 功能目标

1. 文档处理：PDF 转 Markdown、结构可信度处理、分块、向量化和索引。
2. 高级检索：基础检索、MQE、HyDE、候选去重排序、上下文构建和引用。
3. 四类记忆：工作记忆、情景记忆、语义记忆、感知记忆。
4. 学习支持：笔记、进度统计、个性化建议、记忆整合与遗忘、JSON 学习报告。
5. Gradio 交互界面。

