"""学习笔记、概念、进度和报告的命令行入口。"""

from __future__ import annotations

import argparse
from pathlib import Path

from app.learning_service import LearningService
from app.memory import MemoryStore


def parse_arguments() -> argparse.Namespace:
    """读取学习支持命令及其参数。"""
    parser = argparse.ArgumentParser(description="管理智能文档助手的学习记录。")
    parser.add_argument(
        "--memory-db",
        type=Path,
        default=Path("data/memory/learning.db"),
        help="学习记忆 SQLite 文件，默认为 data/memory/learning.db。",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    note_parser = commands.add_parser("add-note", help="记录一条学习笔记。")
    note_parser.add_argument("content", help="笔记正文。")
    note_parser.add_argument(
        "--document-id",
        help="可选的稳定文档 ID，可从索引命令输出中获得。",
    )

    concept_parser = commands.add_parser("add-concept", help="记录一条语义概念。")
    concept_parser.add_argument("--name", required=True, help="概念名称。")
    concept_parser.add_argument("--summary", required=True, help="概念的客观总结。")
    concept_parser.add_argument(
        "--understanding",
        required=True,
        help="使用自己的话写下的个人理解。",
    )

    commands.add_parser("progress", help="查看学习进度和当前建议。")

    report_parser = commands.add_parser("report", help="导出学习报告 JSON 文件。")
    report_parser.add_argument("output_path", type=Path, help="报告输出路径。")
    report_parser.add_argument(
        "--record-limit",
        type=int,
        default=5,
        help="每类最近记录最多导出数量，默认为 5。",
    )
    return parser.parse_args()


def print_progress(service: LearningService) -> None:
    """展示统计数量与基于当前记录生成的建议。"""
    progress = service.get_progress()
    print(
        "学习进度："
        f"文档={progress.document_count} | "
        f"问答={progress.question_count} | "
        f"笔记={progress.note_count} | "
        f"概念={progress.concept_count}"
    )
    print("当前建议：")
    for index, suggestion in enumerate(service.get_suggestions(), start=1):
        print(f"{index}. {suggestion.title}")
        print(f"   原因：{suggestion.reason}")
        print(f"   下一步：{suggestion.next_action}")


def main() -> None:
    """执行一个学习支持命令。"""
    arguments = parse_arguments()
    service = LearningService(MemoryStore(arguments.memory_db))
    service.initialize()

    if arguments.command == "add-note":
        note_id = service.record_note(arguments.content, arguments.document_id)
        print(f"学习笔记已保存，ID={note_id}。")
    elif arguments.command == "add-concept":
        concept_id = service.record_concept(
            name=arguments.name,
            summary=arguments.summary,
            user_understanding=arguments.understanding,
        )
        print(f"语义概念已保存，ID={concept_id}。")
    elif arguments.command == "progress":
        print_progress(service)
    elif arguments.command == "report":
        report_path = service.export_report(
            output_path=arguments.output_path,
            record_limit=arguments.record_limit,
        )
        print(f"学习报告已导出：{report_path}")
    else:
        raise AssertionError(f"未支持的命令：{arguments.command}")


if __name__ == "__main__":
    main()
