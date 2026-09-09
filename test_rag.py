"""第一阶段的手工验证脚本。

用法：
    python test_rag.py data/uploads/你的文件.pdf "文档主要讲了什么？"
"""

from __future__ import annotations

import sys
from pathlib import Path

from app.document_processor import DocumentProcessor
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

    results = rag.retrieve_with_scores(question)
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
