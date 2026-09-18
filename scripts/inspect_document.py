"""手工检查 MarkItDown 转换结果和 Markdown 结构化分块。

用法：
    python -m scripts.inspect_document data/uploads/你的文件.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

from app.document_processor import DocumentProcessor


def main() -> None:
    if len(sys.argv) != 2:
        print("用法：python inspect_document.py <PDF路径>")
        raise SystemExit(1)

    markdown_path, chunks = DocumentProcessor().process_pdf(Path(sys.argv[1]))
    print(f"Markdown 已保存到：{markdown_path}")
    print(f"共得到 {len(chunks)} 个文本块。\n")

    for index, chunk in enumerate(chunks[:5], start=1):
        print(f"[{index}] {chunk.metadata['section_path']}")
        print(chunk.page_content[:400])
        print("-" * 60)


if __name__ == "__main__":
    main()
