# Vue 前端

当前已接入文档库、问答、学习中心以及记忆整合和归档恢复；完整验收仍在进行。问答会话存于 API 单进程内，刷新页面、进程重启或会话过期后开始新的工作记忆；持久化问答记录仍保留。

在项目根目录先启动后端（仅监听本机）：

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

在另一个 PowerShell 窗口中从项目根目录运行：

```powershell
cd frontend
npm install
npm run dev
```

在浏览器打开终端显示的本机地址。运行 `npm run build` 可检查生产构建。

Web 界面使用 Vue 3 和 FastAPI。旧 Gradio 入口已移除。避免多个进程同时写入同一 Chroma 目录。

## 接口入口

FastAPI 启动后可访问 `http://127.0.0.1:8000/docs` 查看请求和响应结构。前端通过 Vite 的 `/api` 代理访问后端。

| 功能 | 路径 |
| --- | --- |
| 连通状态 | `GET /api/health` |
| 集合和目录 | `GET /api/documents/collections`、`GET /api/documents/catalog` |
| 上传和索引 | `POST /api/documents/uploads`、`POST /api/documents/index` |
| 问答 | `POST /api/questions/sessions`、`POST /api/questions/ask` |
| 学习记录 | `GET /api/learning/overview`、`POST /api/learning/notes`、`POST /api/learning/concepts` |
| 记忆与报告 | `/api/learning/memories/*`、`GET /api/learning/report` |

复制标签会创建独立的工作会话。刷新页面也会开始新的工作会话，SQLite 中已保存的问答仍保留。API 使用单进程会话存储，请按上述单进程命令启动。
