"""启动智能文档助手的最小 Gradio 问答界面。"""

from __future__ import annotations

import gradio as gr

from app.application import (
    create_document_indexing_service,
    create_learning_service,
    create_question_answer_service,
    list_document_collection_names,
)
from app.web import (
    SessionQuestionAnswerServices,
    ask_in_session,
    delete_indexed_document,
    export_learning_report,
    get_collection_catalog,
    get_collection_name_choices,
    get_learning_center,
    index_uploaded_markdown,
    save_learning_concept,
    save_learning_note,
)

DEFAULT_COLLECTION_NAME = "ali_interview_markdown"
# 注册表本身是进程级的；其中的 QuestionAnswerService 仍按浏览器会话隔离。
_services = SessionQuestionAnswerServices(create_question_answer_service)


def _session_hash(request: gr.Request) -> str:
    """读取 Gradio 为当前页面生成的唯一会话标识。"""
    if request.session_hash is None:
        raise RuntimeError("Gradio 没有提供当前浏览器会话 ID。")
    return request.session_hash


def handle_ask(
    question: str,
    collection_name: str,
    request: gr.Request,
) -> tuple[str, str, str]:
    """把 Gradio 事件转换为服务层问答调用，并将异常转为界面提示。"""
    try:
        return ask_in_session(
            question,
            collection_name,
            _session_hash(request),
            _services,
        )
    except Exception as error:
        return "", "", f"问答失败：{error}"


def handle_new_conversation(request: gr.Request) -> tuple[str, str, str, str]:
    """清空当前浏览器会话的工作记忆与页面展示，不删除 SQLite 历史。"""
    try:
        _services.clear(_session_hash(request))
    except Exception as error:
        return "", "", "", f"清空会话失败：{error}"
    return "", "", "", "已开始新的对话；历史情景记忆仍保留在 SQLite 中。"


def handle_index(
    uploaded_path: str | None,
    collection_name: str,
    progress: gr.Progress = gr.Progress(),
) -> tuple[gr.Dropdown, str, str, gr.Dropdown]:
    """建立上传 Markdown 的索引，并把目标集合名同步回问答区。"""
    try:
        progress(0, desc="正在准备 Markdown 文档……")
        updated_collection_name, index_status = index_uploaded_markdown(
            uploaded_path,
            collection_name,
            create_document_indexing_service,
        )
        progress(1, desc="索引完成。")
        catalog, choices = get_collection_catalog(
            updated_collection_name, create_document_indexing_service
        )
        collection_choices = get_collection_name_choices(list_document_collection_names)
        return (
            gr.Dropdown(
                choices=collection_choices,
                value=updated_collection_name,
                allow_custom_value=True,
            ),
            index_status,
            catalog,
            gr.Dropdown(choices=choices, value=None),
        )
    except Exception as error:
        return (
            gr.Dropdown(value=collection_name, allow_custom_value=True),
            f"建立索引失败：{error}",
            "",
            gr.Dropdown(),
        )


def handle_refresh_collections(collection_name: str) -> tuple[gr.Dropdown, str]:
    """读取本地 Chroma 的已有集合，并保留用户正在输入的新名称。"""
    try:
        choices = get_collection_name_choices(list_document_collection_names)
        normalized_name = collection_name.strip() if isinstance(collection_name, str) else ""
        return (
            gr.Dropdown(
                choices=choices,
                value=normalized_name or None,
                allow_custom_value=True,
            ),
            f"已读取 {len(choices)} 个 Chroma 集合。",
        )
    except Exception as error:
        return (
            gr.Dropdown(value=collection_name, allow_custom_value=True),
            f"读取集合列表失败：{error}",
        )


def handle_refresh_catalog(collection_name: str) -> tuple[str, gr.Dropdown, str]:
    """刷新当前集合的文档目录。"""
    try:
        catalog, choices = get_collection_catalog(
            collection_name, create_document_indexing_service
        )
        return catalog, gr.Dropdown(choices=choices, value=None), "目录已刷新。"
    except Exception as error:
        return "", gr.Dropdown(choices=[], value=None), f"读取目录失败：{error}"


def handle_delete_document(
    collection_name: str, document_id: str | None
) -> tuple[str, gr.Dropdown, str]:
    """删除已明确选择的一份文档，避免按文件名误删。"""
    try:
        status, catalog, choices = delete_indexed_document(
            collection_name,
            document_id,
            create_document_indexing_service,
        )
        return catalog, gr.Dropdown(choices=choices, value=None), status
    except Exception as error:
        return "", gr.Dropdown(), f"删除失败：{error}"


def handle_refresh_learning() -> tuple[str, str, str, str]:
    """刷新学习中心；最后一个返回值是状态提示。"""
    try:
        overview, suggestions, records = get_learning_center(create_learning_service)
        return overview, suggestions, records, "学习中心已刷新。"
    except Exception as error:
        return "", "", "", f"读取学习记录失败：{error}"


def handle_save_note(
    content: str, document_id: str | None
) -> tuple[str, str, str, str, str]:
    """保存笔记后清空输入并刷新学习展示。"""
    try:
        empty, overview, suggestions, records = save_learning_note(
            content, document_id, create_learning_service
        )
        return empty, overview, suggestions, records, "笔记已保存。"
    except Exception as error:
        return content, "", "", "", f"保存笔记失败：{error}"


def handle_save_concept(
    name: str, summary: str, user_understanding: str
) -> tuple[str, str, str, str, str, str, str]:
    """保存概念后清空三项输入并刷新学习展示。"""
    try:
        empty_name, empty_summary, empty_understanding, overview, suggestions, records = (
            save_learning_concept(
                name, summary, user_understanding, create_learning_service
            )
        )
        return (
            empty_name,
            empty_summary,
            empty_understanding,
            overview,
            suggestions,
            records,
            "概念已保存。",
        )
    except Exception as error:
        return name, summary, user_understanding, "", "", "", f"保存概念失败：{error}"


def handle_export_report() -> tuple[str, str]:
    """导出学习报告，并把文件路径交给 Gradio 下载组件。"""
    try:
        path = export_learning_report(create_learning_service)
        return str(path), f"学习报告已生成：`{path}`"
    except Exception as error:
        return "", f"导出报告失败：{error}"


def handle_unload(request: gr.Request) -> None:
    """在页面关闭或刷新时移除当前会话的服务实例。"""
    if request.session_hash is not None:
        _services.discard(request.session_hash)


def create_demo() -> gr.Blocks:
    """创建完整页面；真实模型、Chroma 与 SQLite 均在事件触发时才初始化。"""
    with gr.Blocks(title="智能文档问答助手") as demo:
        gr.Markdown("# 智能文档问答助手")
        gr.Markdown("文档、问答与学习记录均持久化在本地；连续提问会复用当前页面的工作记忆。")
        with gr.Row():
            collection_name = gr.Dropdown(
                label="当前 Chroma 集合名",
                choices=[DEFAULT_COLLECTION_NAME],
                value=DEFAULT_COLLECTION_NAME,
                allow_custom_value=True,
                info="同一集合内的文档会一起参与检索；不同主题建议使用不同集合。",
            )
            refresh_collections = gr.Button("刷新集合列表")
        collection_status = gr.Markdown("")
        with gr.Tabs():
            with gr.Tab("文档库"):
                gr.Markdown("上传文件时会写入上方集合。可在下方按文档精确删除误放内容。")
                with gr.Accordion("上传并建立 Markdown 索引", open=True):
                    uploaded_file = gr.File(
                        label="Markdown 文件",
                        file_types=[".md"],
                        type="filepath",
                    )
                    index_button = gr.Button("建立索引", variant="primary")
                    index_status = gr.Markdown("")
                with gr.Row():
                    refresh_catalog = gr.Button("刷新文档目录")
                    delete_document = gr.Button("删除所选文档", variant="stop")
                document_catalog = gr.Markdown("点击“刷新文档目录”查看当前集合内容。")
                document_selector = gr.Dropdown(
                    label="选择要删除的文档",
                    choices=[],
                    value=None,
                )
                catalog_status = gr.Markdown("")

            with gr.Tab("问答"):
                question = gr.Textbox(
                    label="问题",
                    placeholder="例如：HashMap 链表达到什么条件会树化？",
                    lines=3,
                )
                with gr.Row():
                    submit = gr.Button("提交问题", variant="primary")
                    new_conversation = gr.Button("新对话")
                answer = gr.Markdown("等待提问。", label="回答")
                citations = gr.Markdown("", label="引用")
                question_status = gr.Markdown("", label="状态")

            with gr.Tab("学习中心"):
                refresh_learning = gr.Button("刷新学习进度")
                learning_overview = gr.Markdown("点击“刷新学习进度”读取记录。")
                learning_suggestions = gr.Markdown("")
                learning_records = gr.Markdown("")
                with gr.Accordion("记录学习笔记", open=False):
                    note_content = gr.Textbox(label="笔记内容", lines=4)
                    note_document_id = gr.Textbox(
                        label="关联文档 ID（可选）",
                        placeholder="可从“文档库”目录复制 document_id",
                    )
                    save_note = gr.Button("保存笔记")
                with gr.Accordion("沉淀结构化概念", open=False):
                    concept_name = gr.Textbox(label="概念名称")
                    concept_summary = gr.Textbox(label="客观总结", lines=3)
                    concept_understanding = gr.Textbox(label="我的理解", lines=3)
                    save_concept = gr.Button("保存概念")
                export_report = gr.Button("导出学习报告")
                report_file = gr.File(label="学习报告下载", interactive=False)
                learning_status = gr.Markdown("")

        event_inputs = [question, collection_name]
        event_outputs = [answer, citations, question_status]
        index_button.click(
            handle_index,
            inputs=[uploaded_file, collection_name],
            outputs=[collection_name, index_status, document_catalog, document_selector],
        )
        refresh_collections.click(
            handle_refresh_collections,
            inputs=[collection_name],
            outputs=[collection_name, collection_status],
        )
        refresh_catalog.click(
            handle_refresh_catalog,
            inputs=[collection_name],
            outputs=[document_catalog, document_selector, catalog_status],
        )
        delete_document.click(
            handle_delete_document,
            inputs=[collection_name, document_selector],
            outputs=[document_catalog, document_selector, catalog_status],
        )
        submit.click(handle_ask, inputs=event_inputs, outputs=event_outputs)
        question.submit(handle_ask, inputs=event_inputs, outputs=event_outputs)
        new_conversation.click(
            handle_new_conversation,
            inputs=None,
            outputs=[question, *event_outputs],
        )
        refresh_learning.click(
            handle_refresh_learning,
            outputs=[learning_overview, learning_suggestions, learning_records, learning_status],
        )
        save_note.click(
            handle_save_note,
            inputs=[note_content, note_document_id],
            outputs=[note_content, learning_overview, learning_suggestions, learning_records, learning_status],
        )
        save_concept.click(
            handle_save_concept,
            inputs=[concept_name, concept_summary, concept_understanding],
            outputs=[concept_name, concept_summary, concept_understanding, learning_overview, learning_suggestions, learning_records, learning_status],
        )
        export_report.click(
            handle_export_report,
            outputs=[report_file, learning_status],
        )
        demo.load(
            handle_refresh_collections,
            inputs=[collection_name],
            outputs=[collection_name, collection_status],
        )
        demo.unload(handle_unload)
    return demo


if __name__ == "__main__":
    create_demo().launch()
