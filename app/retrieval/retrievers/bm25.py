"""面向中文 Markdown 文本块的本地 BM25 词法检索。"""

from __future__ import annotations

from collections import Counter
from math import log
import re
import unicodedata

from langchain_core.documents import Document

_TOKEN_PATTERN = re.compile(r"[\u3400-\u9fff]+|[A-Za-z0-9]+")


def tokenize_chinese_text(text: str) -> tuple[str, ...]:
    """把中文转为单字、相邻双字和英文/数字连续词。

    项目未引入中文分词词典，因此使用可复现的字符 n-gram。单字能保留“衄”
    这类单字线索，双字能保留“自衄”“无汗”“浮紧”等常见医学词组；英文或
    数字连续片段则保留为一个小写词项。
    """
    if not isinstance(text, str):
        raise TypeError("待分词文本必须是字符串。")

    normalized = unicodedata.normalize("NFKC", text).lower()
    tokens: list[str] = []
    for matched in _TOKEN_PATTERN.finditer(normalized):
        term = matched.group(0)
        is_han = "\u3400" <= term[0] <= "\u9fff"  # 判断是否是中文字符
        if not is_han:
            tokens.append(term)  # 英文/数字：保留原样
            continue
        tokens.extend(term)  # 中文：拆成单字
        tokens.extend(
            term[index : index + 2] for index in range(len(term) - 1)
        )  # 中文：拆成相邻双字
    return tuple(tokens)


class ChineseBM25Retriever:
    """在固定文本块集合上执行 BM25 检索，不依赖模型或外部服务。"""

    def __init__(
        self,
        documents: list[Document],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not documents:
            raise ValueError("BM25 至少需要一个文本块。")
        if not isinstance(k1, (int, float)) or isinstance(k1, bool) or k1 <= 0:
            raise ValueError("k1 必须是大于 0 的数字。")
        if not isinstance(b, (int, float)) or isinstance(b, bool) or not 0 <= b <= 1:
            raise ValueError("b 必须是 0 到 1 之间的数字。")

        self._documents = tuple(documents)
        self._k1 = float(k1)
        self._b = float(b)
        self._term_frequencies = tuple(
            Counter(tokenize_chinese_text(document.page_content))
            for document in self._documents
        )
        self._document_lengths = tuple(
            sum(frequencies.values()) for frequencies in self._term_frequencies
        )
        self._average_document_length = sum(self._document_lengths) / len(self._document_lengths)
        # 统计每个词项出现在多少个文档中
        self._document_frequencies = Counter(
            term for frequencies in self._term_frequencies for term in frequencies
        )

    @property
    def document_count(self) -> int:
        """返回参与 BM25 建库的文本块数。"""
        return len(self._documents)

    def retrieve(self, question: str, k: int = 5) -> list[Document]:
        """返回 BM25 排序后的文本块，兼容问答工作流的检索接口。"""
        return [document for document, _score in self.retrieve_with_scores(question, k=k)]

    def retrieve_with_scores(
        self,
        question: str,
        *,
        k: int,
    ) -> list[tuple[Document, float]]:
        """按 BM25 分数从高到低返回 Top-K 文本块。"""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("问题不能为空。")
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k 必须大于 0。")

        query_terms = set(tokenize_chinese_text(question))
        scored_documents = [
            (document, self._score_document(query_terms, index))
            for index, document in enumerate(self._documents)
        ]
        scored_documents.sort(key=self._sort_key)
        return scored_documents[:k]

    def _score_document(self, query_terms: set[str], document_index: int) -> float:
        frequencies = self._term_frequencies[document_index]
        document_length = self._document_lengths[document_index]
        score = 0.0
        for term in query_terms:
            term_frequency = frequencies.get(term, 0)
            if term_frequency == 0:
                continue
            document_frequency = self._document_frequencies[term]
            inverse_document_frequency = log(
                1
                + (len(self._documents) - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )
            length_normalizer = (
                1
                - self._b
                + self._b * (document_length / self._average_document_length)
            )
            score += inverse_document_frequency * (
                term_frequency
                * (self._k1 + 1)
                / (term_frequency + self._k1 * length_normalizer)
            )
        return score

    @staticmethod
    def _sort_key(item: tuple[Document, float]) -> tuple[float, str, int, str]:
        document, score = item
        metadata = document.metadata
        document_id = metadata.get("document_id")
        chunk_index = metadata.get("chunk_index")
        section_path = metadata.get("section_path")
        return (
            -score,
            document_id if isinstance(document_id, str) else "",
            chunk_index if type(chunk_index) is int else -1,
            section_path if isinstance(section_path, str) else "",
        )
