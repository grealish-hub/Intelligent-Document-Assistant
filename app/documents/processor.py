"""组合 PDF 转换与 Markdown 处理，保留现有文档处理入口。"""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document

from app.documents.converters import MarkItDownConverter
from app.documents.markdown_processor import (
    MarkdownChunkConfig,
    MarkdownProcessor,
    MarkdownSplitMode,
    MarkdownStructureAnalysis,
)


class DocumentProcessor:
    """协调转换、暂存与切分；索引仍由应用服务负责。"""

    def __init__(
        self,
        markdown_directory: str | Path = "data/markdown",
        chunk_config: MarkdownChunkConfig | None = None,
    ) -> None:
        self.markdown_directory = Path(markdown_directory)
        self._markdown_processor = MarkdownProcessor(chunk_config=chunk_config)
        self.chunk_config = self._markdown_processor.chunk_config
        self._converter = MarkItDownConverter()

    # 对 Markdown 进行处理的方法 -----------------------------------------------------------------
    @staticmethod
    def analyze_markdown_structure(markdown: str) -> MarkdownStructureAnalysis:
        """分析 Markdown 标题并给出切分建议。"""
        return MarkdownProcessor.analyze_markdown_structure(markdown)

    @staticmethod
    def analyze_markdown_file(markdown_path: str | Path) -> MarkdownStructureAnalysis:
        """读取 Markdown 文件并给出切分建议。"""
        return MarkdownProcessor.analyze_markdown_file(markdown_path)

    def process_markdown_file(
        self,
        markdown_path: str | Path,
        split_mode: MarkdownSplitMode = "markdown_headings",
    ) -> list[Document]:
        """将原生 Markdown 按选定模式切分为文本块。"""
        return self._markdown_processor.process_markdown_file(
            markdown_path, split_mode=split_mode
        )

    def split_markdown(
        self,
        markdown: str,
        source_path: str | Path,
        split_mode: MarkdownSplitMode = "plain_text",
    ) -> list[Document]:
        """切分已有 Markdown，并保留原始文件的来源信息。"""
        return self._markdown_processor.split_markdown(
            markdown, source_path=source_path, split_mode=split_mode
        )

    # 对 PDF 进行处理的方法 -----------------------------------------------------------------
    def convert_pdf_to_markdown(self, pdf_path: str | Path) -> str:
        """将本地 PDF 转换为 Markdown 文本。"""
        return self._converter.convert_pdf_to_markdown(pdf_path)

    def save_markdown(self, source_path: str | Path, markdown: str) -> Path:
        """保存中间 Markdown 文件，供人工检查转换结果。"""
        path = Path(source_path)
        self.markdown_directory.mkdir(parents=True, exist_ok=True)
        output_path = self.markdown_directory / f"{path.stem}.md"
        output_path.write_text(markdown, encoding="utf-8")
        return output_path

    def process_pdf(self, pdf_path: str | Path) -> tuple[Path, list[Document]]:
        """转换 PDF、保存 Markdown，并按纯文本模式切分。"""
        path = self._converter.validate_pdf(pdf_path)
        markdown = self.convert_pdf_to_markdown(path)
        markdown_path = self.save_markdown(path, markdown)
        chunks = self.split_markdown(
            markdown, source_path=path, split_mode="plain_text"
        )
        return markdown_path, chunks


__all__ = [
    "DocumentProcessor",
    "MarkdownChunkConfig",
    "MarkdownSplitMode",
    "MarkdownStructureAnalysis",
]
