"""将本地 PDF 转为 Markdown，并按 Markdown 结构切分为 LangChain Document。"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from markitdown import MarkItDown


HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


@dataclass(frozen=True)
class MarkdownChunkConfig:
    """Markdown 文本块的大小配置。

    ``chunk_size`` 是字符数而非 token 数。首先按标题切分，只有一个标题下的
    内容仍然过长时，才使用 ``RecursiveCharacterTextSplitter`` 做第二次切分。
    """

    chunk_size: int = 1000
    chunk_overlap: int = 150


@dataclass(frozen=True)
class MarkdownSection:
    """一个标题及其直属正文；标题路径单独保存为元数据。"""

    content: str
    heading_path: tuple[str, ...]


class DocumentProcessor:
    """文档处理层，只做转换和分块，不负责向量化或调用 LLM。"""

    def __init__(
        self,
        markdown_directory: str | Path = "data/markdown",
        chunk_config: MarkdownChunkConfig | None = None,
    ) -> None:
        self.markdown_directory = Path(markdown_directory)
        self.chunk_config = chunk_config or MarkdownChunkConfig()
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_config.chunk_size,
            chunk_overlap=self.chunk_config.chunk_overlap,
            # 优先在 Markdown 段落和中文语义边界处分割。
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        )
        # 关闭第三方插件，保证本地转换行为可预测。
        self._converter = MarkItDown(enable_plugins=False)

    def process_pdf(self, pdf_path: str | Path) -> tuple[Path, list[Document]]:
        """将一个 PDF 转存为 Markdown，并返回可被向量化的结构化文本块。"""
        path = self._validate_pdf(pdf_path)
        markdown = self.convert_pdf_to_markdown(path)
        markdown_path = self.save_markdown(path, markdown)
        chunks = self.split_markdown(markdown, source_path=path)
        return markdown_path, chunks

    def convert_pdf_to_markdown(self, pdf_path: str | Path) -> str:
        """仅转换本地 PDF，得到 MarkItDown 生成的 Markdown 文本。"""
        path = self._validate_pdf(pdf_path)
        # convert_local 比通用 convert 更符合“只允许读取本地上传文件”的约束。
        result = self._converter.convert_local(str(path))
        markdown = result.markdown.strip()
        if not markdown:
            raise ValueError("MarkItDown 未从该 PDF 提取出文本；它可能是扫描件或受保护文件。")
        return markdown

    def save_markdown(self, source_path: str | Path, markdown: str) -> Path:
        """保存中间 Markdown 文件，便于人工检查转换质量和分块效果。"""
        path = Path(source_path)
        self.markdown_directory.mkdir(parents=True, exist_ok=True)
        output_path = self.markdown_directory / f"{path.stem}.md"
        output_path.write_text(markdown, encoding="utf-8")
        return output_path

    def split_markdown(self, markdown: str, source_path: str | Path) -> list[Document]:
        """按标题层级切分 Markdown；超长章节才继续按自然文本边界切分。"""
        if not markdown.strip():
            raise ValueError("待切分的 Markdown 不能为空。")

        source = Path(source_path)
        document_id = self._document_id(source)
        documents: list[Document] = []

        for section in self._split_into_sections(markdown):
            for text in self._text_splitter.split_text(section.content):
                content = text.strip()
                if not content:
                    continue

                # Chroma 的 metadata 值应为标量；标题路径使用字符串而不是 list。
                heading_path = " > ".join(section.heading_path) or "文档前言"
                documents.append(
                    Document(
                        page_content=content,
                        metadata={
                            "document_id": document_id,
                            "source_file": source.name,
                            "source_path": str(source.resolve()),
                            "section_path": heading_path,
                            "section_title": section.heading_path[-1] if section.heading_path else "文档前言",
                            "content_type": "markdown",
                        },
                    )
                )

        if not documents:
            raise ValueError("Markdown 中没有可用于检索的正文内容。")

        for chunk_index, document in enumerate(documents):
            document.metadata["chunk_index"] = chunk_index
        return documents

    @staticmethod
    def _validate_pdf(pdf_path: str | Path) -> Path:
        path = Path(pdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"找不到 PDF 文件：{path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"仅支持 PDF 文件，当前文件为：{path.name}")
        return path

    @staticmethod
    def _document_id(source: Path) -> str:
        """根据文件内容生成稳定 ID，后续用于删除旧索引与关联记忆。"""
        content_hash = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
        return f"doc_{content_hash}"

    @staticmethod
    def _split_into_sections(markdown: str) -> list[MarkdownSection]:
        """识别 ATX 标题（# 至 ######），并避免把代码块里的 # 误判为标题。"""
        sections: list[MarkdownSection] = []
        heading_stack: list[str] = []
        content_lines: list[str] = []
        inside_code_fence = False

        def flush_section() -> None:
            content = "\n".join(content_lines).strip()
            if content:
                sections.append(
                    MarkdownSection(content=content, heading_path=tuple(heading_stack))
                )
            content_lines.clear()

        for line in markdown.splitlines():
            if line.strip().startswith(("```", "~~~")):
                inside_code_fence = not inside_code_fence

            match = None if inside_code_fence else HEADING_PATTERN.match(line)
            if match:
                flush_section()
                level = len(match.group(1))
                title = match.group(2).strip()
                heading_stack = heading_stack[: level - 1]
                heading_stack.append(title)
            else:
                content_lines.append(line)

        flush_section()
        return sections
