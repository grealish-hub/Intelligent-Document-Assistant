"""处理本地 PDF 或原生 Markdown，并切分为 LangChain Document。"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
)
from markitdown import MarkItDown


MarkdownSplitMode = Literal["markdown_headings", "plain_text"]


@dataclass(frozen=True, slots=True)
class MarkdownStructureAnalysis: # 用于格式化analyze_markdown_structure()的返回值
    """Markdown 标题结构分析结果及建议的切分模式。"""

    heading_count: int = field(metadata={"description": "文档中标题的总数"})
    heading_levels: tuple[int, ...] = field(metadata={"description": "文档中标题的等级"})
    non_empty_section_count: int = field(metadata={"description": "文档中含正文的章节数"})
    recommended_mode: MarkdownSplitMode
    recommendation_reason: str


@dataclass(frozen=True)
class MarkdownChunkConfig:
    """Markdown 文本块的大小配置。

    ``chunk_size`` 是字符数而非 token 数。首先按标题切分，只有一个标题下的
    内容仍然过长时，才使用 ``RecursiveCharacterTextSplitter`` 做第二次切分。
    """

    chunk_size: int = 1000
    chunk_overlap: int = 150

    # 初始化后检查参数有效性
    def __post_init__(self) -> None:
        """在创建切分器前拒绝无法执行或没有意义的参数组合。"""
        if not isinstance(self.chunk_size, int) or isinstance(self.chunk_size, bool):
            raise TypeError("chunk_size 必须是整数。")
        if not isinstance(self.chunk_overlap, int) or isinstance(
            self.chunk_overlap, bool
        ):
            raise TypeError("chunk_overlap 必须是整数。")
        if self.chunk_size < 1:
            raise ValueError("chunk_size 必须大于 0。")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap 不能小于 0。")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap 必须小于 chunk_size。")


HEADERS_TO_SPLIT_ON = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
    ("####", "Header 4"),
    ("#####", "Header 5"),
    ("######", "Header 6"),
]

_ATX_HEADING_PATTERN = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*))?$") # 匹配 ATX 标题
_FENCED_CODE_OPEN_PATTERN = re.compile(r"^ {0,3}(`{3,}|~{3,})") # 匹配围栏代码块


class DocumentProcessor:
    """文档处理层，只做转换、读取和分块，不负责向量化或调用 LLM。"""

    def __init__(
        self,
        markdown_directory: str | Path = "data/markdown",
        chunk_config: MarkdownChunkConfig | None = None,
    ) -> None:
        self.markdown_directory = Path(markdown_directory)
        self.chunk_config = chunk_config or MarkdownChunkConfig()
        self._markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=HEADERS_TO_SPLIT_ON, strip_headers=False
        )
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_config.chunk_size,
            chunk_overlap=self.chunk_config.chunk_overlap,
            # 优先在 Markdown 段落和中文语义边界处分割。
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        )
        # 关闭第三方插件，保证本地转换行为可预测。
        self._converter = MarkItDown(enable_plugins=False)

    @staticmethod
    def analyze_markdown_structure(markdown: str) -> MarkdownStructureAnalysis:
        """分析 Markdown 的 ATX 标题结构，并给出确定性的切分建议。

        只统计围栏代码块之外、标题文本非空且符合 ATX 语法的标题。
        至少有两个有效标题，并且至少一个标题章节含有正文时，建议按标题
        切分；否则建议纯文本切分。该方法只提供建议，不执行实际切分。
        """
        if not isinstance(markdown, str):
            raise TypeError("markdown 必须是字符串。")

        lines = markdown.splitlines()
        heading_positions: dict[int, int] = {} # {行号:标题级别}
        fence_character: str | None = None # 当前打开的围栏字符（` 或 ~），None 表示不在代码块内
        fence_length = 0 # 围栏的长度（至少 3）

        """状态转换逻辑：
        在代码块内 → 查找相同或更多数量的闭合围栏，匹配则退出代码块状态
        不在代码块内 → 检查是否遇到开头的围栏（``` 或 ~~~），遇到则进入代码块状态
        不在代码块内且不是围栏 → 用 _ATX_HEADING_PATTERN 匹配 ATX 标题
        """

        for line_number, line in enumerate(lines):
            if fence_character is not None: # 在代码块内
                closing_pattern = re.compile(
                    rf"^ {{0,3}}{re.escape(fence_character)}"
                    rf"{{{fence_length},}}[ \t]*$"
                )
                if closing_pattern.match(line):
                    fence_character = None
                    fence_length = 0
                continue

            fence_match = _FENCED_CODE_OPEN_PATTERN.match(line) # 检查是否遇到围栏代码块
            if fence_match:
                fence = fence_match.group(1)
                fence_character = fence[0]
                fence_length = len(fence)
                continue

            heading_match = _ATX_HEADING_PATTERN.match(line) # 匹配 ATX 标题
            if heading_match is None:
                continue

            title = (heading_match.group(2) or "").strip()
            # CommonMark 允许标题末尾出现由空格隔开的闭合井号。
            title = re.sub(r"[ \t]+#+[ \t]*$", "", title).strip()
            if title:
                heading_positions[line_number] = len(heading_match.group(1)) # 记录标题级别

        heading_levels = tuple(heading_positions.values())
        non_empty_section_count = 0
        if heading_positions:
            heading_line_numbers = set(heading_positions)
            first_heading_line = next(iter(heading_positions)) # 取出第一个标题行号
            section_has_content = False

            for line_number in range(first_heading_line + 1, len(lines)):
                if line_number in heading_line_numbers: # 遇到标题行
                    if section_has_content: # 且之前有正文
                        non_empty_section_count += 1
                    section_has_content = False
                elif lines[line_number].strip(): # 不是标题的行,且非空 
                    section_has_content = True

            if section_has_content: # 最后一个标题章节有正文,用于收尾
                non_empty_section_count += 1

        if not markdown.strip():
            recommended_mode: MarkdownSplitMode = "plain_text"
            reason = "Markdown 内容为空，暂时无法分析标题结构。"
        elif len(heading_levels) >= 2 and non_empty_section_count >= 1:
            recommended_mode = "markdown_headings"
            reason = (
                f"检测到 {len(heading_levels)} 个有效标题，"
                f"其中 {non_empty_section_count} 个标题章节包含正文，"
                "建议按 Markdown 标题切分。"
            )
        elif not heading_levels:
            recommended_mode = "plain_text"
            reason = "未检测到有效的 Markdown 标题，建议按纯文本切分。"
        elif len(heading_levels) < 2:
            recommended_mode = "plain_text"
            reason = (
                f"仅检测到 {len(heading_levels)} 个有效标题，"
                "章节边界信息较少，建议按纯文本切分。"
            )
        else:
            recommended_mode = "plain_text"
            reason = "检测到标题，但标题章节没有正文，建议按纯文本切分。"

        return MarkdownStructureAnalysis(
            heading_count=len(heading_levels),
            heading_levels=heading_levels,
            non_empty_section_count=non_empty_section_count,
            recommended_mode=recommended_mode,
            recommendation_reason=reason,
        )

    @classmethod
    def analyze_markdown_file(
        cls,
        markdown_path: str | Path,
    ) -> MarkdownStructureAnalysis:
        """校验并读取本地 Markdown 文件，再委托纯文本结构分析。"""
        path = cls._validate_markdown(markdown_path)
        markdown = path.read_text(encoding="utf-8")
        return cls.analyze_markdown_structure(markdown)

    def process_pdf(self, pdf_path: str | Path) -> tuple[Path, list[Document]]:
        """将一个 PDF 转存为 Markdown，并返回可被向量化的结构化文本块。"""
        path = self._validate_pdf(pdf_path)
        markdown = self.convert_pdf_to_markdown(path)
        markdown_path = self.save_markdown(path, markdown)
        chunks = self.split_markdown(
            markdown,
            source_path=path,
            split_mode="plain_text",
        )
        return markdown_path, chunks

    def process_markdown_file(
        self,
        markdown_path: str | Path,
        split_mode: MarkdownSplitMode = "markdown_headings",
    ) -> list[Document]:
        """直接读取原生 Markdown 文件并返回可被向量化的结构化文本块。

        原生 Markdown 默认假定标题结构可信，因此默认按标题切分；调用方仍可
        显式选择 `plain_text`，使用纯文本切分策略。

        Args:
            markdown_path: 本地 UTF-8 Markdown 文件路径。
            split_mode: 实际采用的切分模式，支持标题切分和纯文本切分。

        Returns:
            list[Document]: 已包含稳定文档 ID、来源和章节 metadata 的文本块。

        Raises:
            FileNotFoundError: 文件不存在时抛出。
            ValueError: 文件不是 `.md` 文件，或文件内容为空时抛出。
            UnicodeDecodeError: 文件不是有效 UTF-8 文本时抛出。
        """
        path = self._validate_markdown(markdown_path)
        markdown = path.read_text(encoding="utf-8")
        if not markdown.strip():
            raise ValueError("Markdown 文件中没有可用于切分的正文内容。")

        return self.split_markdown(
            markdown,
            source_path=path,
            split_mode=split_mode,
        )

    def convert_pdf_to_markdown(self, pdf_path: str | Path) -> str:
        """仅转换本地 PDF，得到 MarkItDown 生成的 Markdown 文本。"""
        path = self._validate_pdf(pdf_path)
        # convert_local 比通用 convert 更符合“只允许读取本地上传文件”的约束。
        result = self._converter.convert_local(str(path))
        markdown = result.markdown.strip()
        if not markdown:
            raise ValueError(
                "MarkItDown 未从该 PDF 提取出文本；它可能是扫描件或受保护文件。"
            )
        # 归一化 Unicode 字符，NFKC模式,消除因 PDF 字体嵌入或编码差异导致的"同一字符不同编码"问题
        return unicodedata.normalize("NFKC", markdown)

    def save_markdown(self, source_path: str | Path, markdown: str) -> Path:
        """保存中间 Markdown 文件，便于人工检查转换质量和分块效果。"""
        path = Path(source_path)
        self.markdown_directory.mkdir(parents=True, exist_ok=True)
        output_path = self.markdown_directory / f"{path.stem}.md"
        output_path.write_text(markdown, encoding="utf-8")
        return output_path

    def split_markdown(
        self,
        markdown: str,
        source_path: str | Path,
        split_mode: MarkdownSplitMode = "plain_text",
    ) -> list[Document]:
        """根据标题可信度选择结构切分或纯文本切分，再限制文本块长度。"""
        if not markdown.strip():
            raise ValueError("待切分的 Markdown 不能为空。")
        if split_mode not in ("markdown_headings", "plain_text"):
            raise ValueError(
                "split_mode 必须是 markdown_headings 或 plain_text。"
            )

        # MarkItDown转换出来的.md文件中,标题不一定是合理的,此处显式决定是否依据标题#符号切分
        if split_mode == "markdown_headings":
            sections = self._markdown_splitter.split_text(markdown)
        else:
            sections = [Document(page_content=markdown)]
        chunks = self._text_splitter.split_documents(sections)

        source = Path(source_path)
        document_id = self._document_id(source=source)

        if not chunks:
            raise ValueError("MarkItDown 没有可用于检索的正文内容。")

        for chunk_index, chunk in enumerate(chunks):
            headings = [
                str(chunk.metadata[metadata_key])
                for _, metadata_key in HEADERS_TO_SPLIT_ON
                if chunk.metadata.get(metadata_key)
            ]
            section_path = " > ".join(headings)

            chunk.metadata.update(
                {
                    "document_id": document_id, # 所属文档的唯一标识,基于文档内的容哈希生成
                    "source_file": source.name,
                    "source_path": str(source.resolve()),
                    "section_path": section_path or "无标题正文",
                    "section_title": headings[-1] if headings else "无标题正文",
                    "content_type": "markdown",
                    "chunk_index": chunk_index, # 文本块的索引
                    "structure_mode": split_mode,
                }
            )

        return chunks

    @staticmethod
    def _validate_pdf(pdf_path: str | Path) -> Path:
        path = Path(pdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"找不到 PDF 文件：{path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"仅支持 PDF 文件，当前文件为：{path.name}")
        return path

    @staticmethod
    def _validate_markdown(markdown_path: str | Path) -> Path:
        """确认输入是存在的 Markdown 文件。"""
        path = Path(markdown_path)
        if not path.is_file():
            raise FileNotFoundError(f"找不到 Markdown 文件：{path}")
        if path.suffix.lower() != ".md":
            raise ValueError(f"仅支持 Markdown 文件，当前文件为：{path.name}")
        return path

    @staticmethod
    def _document_id(source: Path) -> str:
        """根据文件内容生成稳定 ID，后续用于删除旧索引与关联记忆。"""
        content_hash = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
        return f"doc_{content_hash}"
