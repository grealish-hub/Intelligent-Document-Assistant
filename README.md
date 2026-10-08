# 智能文档问答助手

这是一个循序渐进实现的 LangChain 与 LangGraph 学习项目。当前已完成原生 Markdown 索引、可切换检索问答、SQLite 学习记忆、可恢复的问答归档和 Gradio 三标签页。

项目的当前状态、学习路线和下一步以 [PROJECT_HANDOFF.md](PROJECT_HANDOFF.md) 为准。

- [当前版本需求与验收标准](docs/REQUIREMENTS.md)
- [Python、页面、命令行与数据接口](docs/INTERFACES.md)

## 目录说明

```text
app/       核心业务模块：文档处理、检索、工作流、记忆与应用服务
scripts/   命令行入口：索引、问答、评测、学习记录和 PDF 检查
tests/     不依赖真实模型或 Chroma 的离线回归测试
data/      本地运行产生的数据、题集和受版本控制的占位文件
web.py     Gradio Web 页面启动入口
```

## 常用命令

所有命令均从项目根目录执行。

```powershell
# 运行当前检索评测规则的离线测试
python -m tests.test_retrieval_evaluation

# 对现有 Chroma 集合执行真实基础检索评测
python -m scripts.evaluate_retrieval .\data\evaluations\ali_interview_retrieval.json --collection-name "ali_interview_markdown" --k 3

# 运行全部离线回归测试
Get-ChildItem tests\test_*.py | ForEach-Object {
    python -m ("tests." + $_.BaseName)
}

# 启动 Gradio 页面
python web.py
```

`scripts/` 内还有 `index_markdown`、`ask`、`learning` 与 `inspect_document` 等入口。例如：`python -m scripts.index_markdown <Markdown路径>`。
