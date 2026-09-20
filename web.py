"""智能文档助手的 Gradio 启动入口。"""

from app.ui.web import create_demo


if __name__ == "__main__":
    create_demo().launch()
