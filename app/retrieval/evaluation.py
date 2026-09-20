"""基础向量检索的可重复评测规则。"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Protocol

from langchain_core.documents import Document


@dataclass(frozen=True, slots=True)
class RetrievalEvaluationCase:
    """一题人工标注的检索期望，不包含模型回答是否正确的判断。"""

    identifier: str
    question: str
    expected_source_file: str
    expected_section_contains: str


@dataclass(frozen=True, slots=True)
class RetrievalEvaluationHit:
    """评测报告中保留的一条 Top-K 检索结果。"""

    rank: int
    source_file: str
    section_path: str
    chunk_index: int
    distance: float


@dataclass(frozen=True, slots=True)
class RetrievalEvaluationResult:
    """单题的命中结论与可复查的检索证据。"""

    case: RetrievalEvaluationCase
    matched: bool
    hits: tuple[RetrievalEvaluationHit, ...]


class _ScoredRetriever(Protocol):
    """评测所需的最小检索契约，避免依赖具体 Chroma 实现。"""

    def retrieve_with_scores(
        self, question: str, *, k: int
    ) -> list[tuple[Document, float]]: ...


def load_retrieval_evaluation_cases(
    benchmark_path: str | Path,
) -> list[RetrievalEvaluationCase]:
    """读取并严格校验 UTF-8 JSON 格式的人工评测题集。"""
    path = Path(benchmark_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("cases"), list):
        raise ValueError("评测文件必须是包含 cases 数组的 JSON 对象。")

    cases: list[RetrievalEvaluationCase] = []
    identifiers: set[str] = set()
    for index, item in enumerate(payload["cases"], start=1):
        if not isinstance(item, dict):
            raise ValueError(f"第 {index} 个评测项必须是对象。")
        expected = item.get("expected")
        if not isinstance(expected, dict):
            raise ValueError(f"第 {index} 个评测项必须包含 expected 对象。")
        values = {
            "identifier": item.get("id"),
            "question": item.get("question"),
            "expected_source_file": expected.get("source_file"),
            "expected_section_contains": expected.get("section_contains"),
        }
        if not all(isinstance(value, str) and value.strip() for value in values.values()):
            raise ValueError(f"第 {index} 个评测项包含空白或无效字段。")
        identifier = values["identifier"].strip()
        if identifier in identifiers:
            raise ValueError(f"评测项 ID 重复：{identifier}")
        identifiers.add(identifier)
        cases.append(
            RetrievalEvaluationCase(
                identifier=identifier,
                question=values["question"].strip(),
                expected_source_file=values["expected_source_file"].strip(),
                expected_section_contains=values["expected_section_contains"].strip(),
            )
        )
    if not cases:
        raise ValueError("评测文件至少需要一题。")
    return cases


def evaluate_retrieval(
    retriever: _ScoredRetriever,
    cases: list[RetrievalEvaluationCase],
    *,
    k: int = 3,
) -> list[RetrievalEvaluationResult]:
    """逐题执行 Top-K 检索，并按来源与章节判断是否召回预期资料。"""
    if k < 1:
        raise ValueError("k 必须大于 0。")
    if not cases:
        raise ValueError("cases 不能为空。")

    results: list[RetrievalEvaluationResult] = []
    for case in cases:
        scored_documents = retriever.retrieve_with_scores(case.question, k=k)
        hits: list[RetrievalEvaluationHit] = []
        for rank, (document, distance) in enumerate(scored_documents, start=1):
            metadata = document.metadata
            source_file = str(metadata.get("source_file", "未知来源"))
            section_path = str(metadata.get("section_path", "无章节"))
            chunk_index = metadata.get("chunk_index", -1)
            if type(chunk_index) is not int:
                chunk_index = -1
            hits.append(
                RetrievalEvaluationHit(
                    rank=rank,
                    source_file=source_file,
                    section_path=section_path,
                    chunk_index=chunk_index,
                    distance=float(distance),
                )
            )

        matched = any(
            hit.source_file == case.expected_source_file # 来源文件名精确匹配
            and case.expected_section_contains in hit.section_path # 章节路径包含预期章节
            for hit in hits
        )
        results.append(
            RetrievalEvaluationResult(case=case, matched=matched, hits=tuple(hits))
        )
    return results


def format_retrieval_evaluation(
    results: list[RetrievalEvaluationResult],
    *,
    value_label: str = "distance",
) -> str:
    """输出适合终端人工复查的基线报告。"""
    if not results:
        raise ValueError("results 不能为空。")
    if not isinstance(value_label, str) or not value_label.strip():
        raise ValueError("value_label 必须是非空字符串。")
    passed_count = sum(result.matched for result in results)
    lines = [
        "基础检索评测结果："
        f"命中={passed_count}/{len(results)} | "
        f"Recall@K={passed_count / len(results):.1%}",
    ]
    for result in results:
        case = result.case
        status = "PASS" if result.matched else "MISS"
        lines.append(
            f"\n[{status}] {case.identifier}：{case.question}\n"
            f"预期：{case.expected_source_file} > {case.expected_section_contains}"
        )
        for hit in result.hits:
            lines.append(
                f"  Top {hit.rank} | {value_label}={hit.distance:.4f} | "
                f"{hit.source_file} > {hit.section_path} > 块 {hit.chunk_index}"
            )
    return "\n".join(lines)
