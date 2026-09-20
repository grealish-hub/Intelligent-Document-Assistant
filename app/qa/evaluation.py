"""复用真实问答工作流，对检索上下文与模型回答进行人工验收。"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel

from app.retrieval import RetrievalEvaluationCase
from app.retrieval.retrievers.base import DocumentRetriever
from app.qa.workflow import Citation, build_rag_graph


@dataclass(frozen=True, slots=True)
class AnswerEvaluationResult:
    """一题无记忆问答评测的上下文、回答与引用快照。"""

    case: RetrievalEvaluationCase
    context: str
    answer: str
    citations: tuple[Citation, ...]


def evaluate_generated_answers(
    retriever: DocumentRetriever,
    chat_model: BaseChatModel,
    cases: list[RetrievalEvaluationCase],
    *,
    retrieve_k: int,
    max_context_characters: int,
) -> list[AnswerEvaluationResult]:
    """对题集逐题执行“检索 -> 生成”，不启用任何记忆写入。"""
    if not cases:
        raise ValueError("cases 不能为空。")

    graph = build_rag_graph(
        retriever,
        chat_model,
        retrieve_k=retrieve_k,
        max_context_characters=max_context_characters,
    )
    results: list[AnswerEvaluationResult] = []
    for case in cases:
        state = graph.invoke({"question": case.question})
        context = state.get("context")
        answer = state.get("answer")
        citations = state.get("citations")
        if not isinstance(context, str) or not isinstance(answer, str):
            raise RuntimeError("问答工作流没有返回有效的上下文或回答。")
        if not isinstance(citations, list):
            raise RuntimeError("问答工作流没有返回有效的引用列表。")
        results.append(
            AnswerEvaluationResult(
                case=case,
                context=context,
                answer=answer,
                citations=tuple(citations),
            )
        )
    return results


def format_answer_evaluation(
    results: list[AnswerEvaluationResult],
    *,
    show_context: bool = False,
) -> str:
    """输出适合人工核验的预期章节、回答和实际引用。"""
    if not results:
        raise ValueError("results 不能为空。")

    lines = ["回答验收说明：仅用于文档检索与回答质量核验，不构成医疗建议。"]
    for result in results:
        case = result.case
        lines.extend(
            [
                f"\n[{case.identifier}] {case.question}",
                f"预期章节：{case.expected_source_file} > {case.expected_section_contains}",
                f"回答：\n{result.answer}",
                "实际引用：",
            ]
        )
        if not result.citations:
            lines.append("  无。")
        for index, citation in enumerate(result.citations, start=1):
            lines.append(
                f"  [资料{index}] {citation['source_file']} > "
                f"{citation['section_path']} > 块 {citation['chunk_index']}"
            )
        if show_context:
            lines.append(f"实际发送上下文：\n{result.context}")
    return "\n".join(lines)
