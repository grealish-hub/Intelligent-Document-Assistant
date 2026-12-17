# 智能文档问答助手

一个面向本地学习资料的文档问答与学习记录项目，使用 LangChain 和 LangGraph 构建检索增强生成（RAG）流程。上传 Markdown 文档后，可以围绕资料提问、查看引用，记录笔记和概念，并整理已有的问答记忆。

项目参考 Datawhale [Hello-Agents](https://github.com/datawhalechina/hello-agents) 教程第 8.4 节，旨在通过一个可运行的应用学习文档处理、检索、工作流和记忆系统的设计。

## 功能

- **文档库**：上传原生 Markdown，分析标题结构并选择切分方式，建立索引、查看文档信息和删除指定文档。
- **文档问答**：支持向量检索、中文 BM25 和两者融合检索；回答展示来源文件、章节和文本块编号。
- **学习记忆**：使用会话工作记忆辅助连续对话，保存问答历史、用户概念、学习笔记和文档感知信息。
- **学习中心**：查看学习进度和建议，保存笔记与概念，生成概念复习清单并导出 JSON 报告。
- **记忆整理**：预览旧记录、生成并编辑问答摘要，确认保存后选择来源问答进行可恢复归档。
- **Web 界面**：使用 Vue 3 前端和 FastAPI 接口，在浏览器中管理文档与学习记录。

## 技术栈

| 组成 | 技术 |
| --- | --- |
| 前端 | Vue 3、Vite |
| 应用与工作流 | Python、FastAPI、LangChain、LangGraph |
| 模型 | DeepSeek 聊天模型；通过 OpenAI 兼容接口接入 Embedding |
| 文档处理 | MarkItDown、LangChain 文本切分器 |
| 检索与存储 | Chroma、中文 BM25、SQLite |

## 快速开始

以下命令在项目根目录的 PowerShell 中执行。运行需要 Python、Node.js 和 npm，以及可用的 DeepSeek 和 Embedding 服务凭据。

### 1. 安装 Python 依赖

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. 配置模型服务

在项目根目录创建 `.env`，填写自己的服务地址和密钥：

```dotenv
DEEPSEEK_API_KEY=你的密钥
DEEPSEEK_BASE_URL=你的聊天模型接口地址
SILICONFLOW_API_KEY=你的密钥
SILICONFLOW_BASE_URL=你的Embedding接口地址
```

当前代码使用 `deepseek:deepseek-flash` 和 `BAAI/bge-m3`；如果使用其他兼容服务或模型，需要相应调整 [app/models.py](app/models.py)。请勿将包含真实密钥的 `.env` 提交到仓库。

### 3. 启动 Vue 界面

在第一个终端启动本地接口：

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

在第二个终端安装前端依赖并启动开发服务器：

```powershell
cd frontend
npm install
npm run dev
```

在浏览器打开前端终端显示的本机地址。

## 使用流程

1. 在**文档库**中选择集合，上传 `.md` 文件，查看结构分析并选择切分模式，然后建立索引。
2. 在**问答**中选择检索模式，提出问题并查看回答及其引用。
3. 在**学习中心**记录笔记和概念、查看进度或导出学习报告。
4. 按需预览旧记录，生成并确认整合摘要，再选择摘要的来源问答进行归档或恢复。

## 项目结构

```text
frontend/             Vue 3 前端
app/api/              FastAPI 接口与会话适配
app/documents/        文档转换、Markdown 处理和索引服务
app/retrieval/        向量、BM25 和混合检索
app/qa/               LangGraph 问答工作流与应用服务
app/memory/           工作记忆及 SQLite 持久化
app/learning/         学习记录、报告与记忆整理
scripts/              命令行与评测入口
tests/                测试
```

## 使用边界

- 页面当前支持上传原生 Markdown。PDF 转换器已提供底层能力，但 PDF、Word 等格式尚未形成页面上传与转换闭环。
- 文档块保存在本地 Chroma，学习记录保存在本地 SQLite；问答会调用配置的模型和 Embedding 服务。使用外部服务前，请确认资料适合发送至对应服务商。
- Vue 页面刷新或会话过期会开启新的工作记忆；已保存的问答历史仍保留在 SQLite 中。
- 记忆归档是可恢复的，仅针对已保存摘要的来源问答；不会删除原问答或引用。
- 项目以本地学习和实验为目标，不包含账户体系、多租户权限或面向公网的部署方案。
- 项目仍在持续开发中

