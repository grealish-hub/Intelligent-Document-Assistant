"""第一阶段的手工验证脚本。

用法：
    python test_rag.py data/uploads/你的文件.pdf "文档主要讲了什么？"
"""

from __future__ import annotations

import sys
from pathlib import Path

from app.document_processor import DocumentProcessor, MarkdownChunkConfig
from app.models import get_embeddings
from app.rag import DocumentRAG


def main() -> None:
    if len(sys.argv) != 3:
        print('用法：python test_rag.py <PDF路径> "问题"')
        raise SystemExit(1)

    pdf_path = Path(sys.argv[1])
    question = sys.argv[2]

    processor = DocumentProcessor()
    markdown_path, documents = processor.process_pdf(pdf_path=pdf_path)
    print(f"已转换为 Markdown 文件：{markdown_path}")

    rag = DocumentRAG(get_embeddings())
    chunk_count = rag.index_documents(documents)
    print(f"已写入 {chunk_count} 个文本块。")
    print()

    probe_prefix = "所谓的多头注意力机制其实就是"
    probe_document = next(
        (document for document in documents if probe_prefix in document.page_content),
        None,
    )

    if probe_document is None:
        raise RuntimeError(f"找不到用于自检的文本块：{probe_prefix}")

    probe_result, probe_distance = rag.retrieve_with_scores(
        probe_document.page_content,
        k=1,
    )[0]

    print(
        "自检结果："
        f"目标 chunk={probe_document.metadata['chunk_index']}，"
        f"返回 chunk={probe_result.metadata['chunk_index']}，"
        f"distance={probe_distance:.4f}"
    )

    ranked_results = rag.retrieve_with_scores(question, k=len(documents))

    target_chunk_index = probe_document.metadata["chunk_index"]
    target_rank = next(
        index
        for index, (document, _score) in enumerate(ranked_results, start=1)
        if document.metadata["chunk_index"] == target_chunk_index
    )
    target_score = ranked_results[target_rank - 1][1]

    print(
        f"诊断结果：目标 chunk={target_chunk_index} 在 "
        f"{len(ranked_results)} 个候选中排名第 {target_rank}，"
        f"distance={target_score:.4f}"
    )

    results = ranked_results[:5]
    # results = rag.retrieve_with_scores(question)
    print(f"问题：{question}")
    print()

    for index, (document, score) in enumerate(results, start=1):
        metadata = document.metadata
        print(
            f"[{index}] distance={score:.4f} | "
            f"{metadata['source_file']}，章节：{metadata['section_path']}"
        )
        print(document.page_content[:300].replace("\n", " "))
        print("-" * 60)


if __name__ == "__main__":
    main()
