"""第一阶段的手工验证脚本。

用法：
    python test_rag.py data/uploads/你的文件.pdf "文档主要讲了什么？"
"""

from __future__ import annotations

import sys
from pathlib import Path

from app.models import get_embeddings
from app.rag import DocumentRAG


def main() -> None:
    if len(sys.argv) != 3:
        print('用法：python test_rag.py <PDF路径> "问题"')
        raise SystemExit(1)

    pdf_path = Path(sys.argv[1])
    question = sys.argv[2]

    rag = DocumentRAG(get_embeddings())
    chunk_count = rag.index_pdf(pdf_path)
    print(f"已写入 {chunk_count} 个文本块。\\n")

    results = rag.retrieve(question)
    print(f"问题：{question}\\n")
    for index, document in enumerate(results, start=1):
        metadata = document.metadata
        print(f"[{index}] {metadata['source_file']}，第 {metadata['source_page']} 页")
        print(document.page_content[:300].replace("\\n", " "))
        print("-" * 60)


if __name__ == "__main__":
    main()
