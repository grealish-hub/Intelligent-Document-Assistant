# 项目协作说明

本项目用于学习如何使用 LangChain 和 LangGraph 重建 Datawhale Hello-Agents 教程第 8.4 节的“智能文档问答助手”。目标是保留教程 demo 的主要功能，同时让学习者理解项目设计、代码职责和实现过程，不以快速生成完整成品为首要目标。

## 协作方式

- 默认使用中文交流。
- 采用教师式、渐进式教学：先说明当前函数解决什么问题，再定义输入输出，拆解实现步骤，逐段给出代码，并解释关键代码的作用和设计原因。
- 用户已明确授权由 Codex 直接修改代码。仍需保持渐进式教学：每轮先说明当前目标、输入输出和设计原因，再直接修改，随后检查并详细解释改动。当前每轮实现量可约为最初小步骤的两倍，但仍应围绕一个可完整验证的主题，不一次跨越大量模块。
- 不要一次性给出整个 demo。每轮聚焦一个可验证的小目标，并说明该目标在整体架构中的位置。
- 用户提出疑问时，优先解释事实、边界和取舍；如果之前的建议不准确，应明确纠正。
- 修改项目前先阅读 `PROJECT_HANDOFF.md`，以其中记录的当前代码状态和下一步为准；再读取相关源码确认状态没有变化。
- 不要读取或展示 `.env` 中的密钥。

## 技术范围

- 聊天模型：DeepSeek，由 `app/models.py:get_chat_model()` 提供；当前模型为 `deepseek:deepseek-flash`。
- Embedding：OpenAI 兼容接口（当前为 SiliconFlow），由 `app/models.py:get_embeddings()` 提供。
- 文档转换：MarkItDown。
- 文本切分：LangChain `MarkdownHeaderTextSplitter` 与 `RecursiveCharacterTextSplitter`，但只有在标题结构可信时才启用标题切分。
- 向量存储：本地 Chroma。
- 工作流：LangGraph。
- 长期结构化数据：计划使用 SQLite。
- Web 界面：最后接入 Gradio。

## 当前阶段策略

- `Happy-LLM-0727.pdf` 经 MarkItDown 转换后没有可信的 Markdown 标题，且正文、代码和部分兼容字符混杂，已确认会影响向量检索质量。
- 暂停继续针对该 PDF 调整分块、MQE 融合或 HyDE；先假定已实现的基础检索接口可用。最小 LangGraph 和问答情景记忆主链路已完成，继续实现工作记忆、语义记忆、感知记忆、学习支持和 Gradio 闭环。
- 整体项目完成后，优先换用结构可信的原生 Markdown 或更高质量的 PDF 转换结果重新验证；若仍有问题，再恢复 RRF、HyDE、重排和 PDF 增强处理。

## 功能目标

1. 文档处理：PDF 转 Markdown、结构可信度处理、分块、向量化和索引。
2. 高级检索：基础检索、MQE、HyDE、候选去重排序、上下文构建和引用。
3. 四类记忆：工作记忆、情景记忆、语义记忆、感知记忆。
4. 学习支持：笔记、进度统计、个性化建议、记忆整合与遗忘、JSON 学习报告。
5. Gradio 交互界面。
