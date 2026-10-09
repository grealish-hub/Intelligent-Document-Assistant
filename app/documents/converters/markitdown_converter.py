"""使用 MarkItDown 从本地 PDF 提取 Markdown。"""

from __future__ import annotations

import unicodedata
from pathlib import Path

from markitdown import MarkItDown


class MarkItDownConverter:
    """负责文件格式转换，不分析标题或切分文本。"""

    def __init__(self) -> None:
        # 关闭第三方插件，保证本地转换行为可预测。
        self._converter = MarkItDown(enable_plugins=False)

    def convert_pdf_to_markdown(self, pdf_path: str | Path) -> str:
        """校验本地 PDF，返回非空的 Markdown 文本。"""
        path = self.validate_pdf(pdf_path)
        # convert_local 比通用 convert 更符合“只允许读取本地上传文件”的约束。
        result = self._converter.convert_local(str(path))
        markdown = result.markdown.strip()
        if not markdown:
            raise ValueError(
                "MarkItDown 未从该 PDF 提取出文本；它可能是扫描件或受保护文件。"
            )
        # PDF 字体嵌入或编码差异可能生成兼容字符。
        return unicodedata.normalize("NFKC", markdown)

    @staticmethod
    def validate_pdf(pdf_path: str | Path) -> Path:
        """确认转换输入是存在的 PDF 文件。"""
        path = Path(pdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"找不到 PDF 文件：{path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"仅支持 PDF 文件，当前文件为：{path.name}")
        return path
