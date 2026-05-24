"""README structure checks for course-report packaging."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from src.utils.io import save_csv


EXPECTED_SECTIONS = [
    "方法总览",
    "工程结构",
    "环境配置",
    "一键 Quick",
    "一键 Extended",
    "分步骤运行",
    "CLI 运行",
    "输出说明",
    "Synthetic Demo Dataset",
    "真实数据接入",
    "实验表格说明",
    "图像说明",
    "测试",
    "与课程报告章节对应关系",
    "常见问题",
    "程序提交说明",
    "局限性声明",
]


def read_markdown_sections(readme_path: str | Path) -> list[str]:
    """Extract level-two section titles from README Markdown."""
    path = Path(readme_path)
    if not path.exists():
        return []
    sections: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            sections.append(line.replace("## ", "", 1).strip())
    return sections


def find_command_blocks(readme_path: str | Path) -> list[str]:
    """Extract bash command lines from fenced code blocks."""
    path = Path(readme_path)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    commands: list[str] = []
    for block in re.findall(r"```(?:bash|text)?\n(.*?)```", text, flags=re.DOTALL):
        for line in block.splitlines():
            stripped = line.strip()
            if stripped.startswith(("python ", "pytest", "pip ", "conda ")):
                commands.append(stripped)
    return commands


def audit_readme(readme_path: str | Path) -> pd.DataFrame:
    """Audit README sections and runnable command coverage."""
    sections = read_markdown_sections(readme_path)
    commands = find_command_blocks(readme_path)
    rows: list[dict[str, object]] = []
    for section in EXPECTED_SECTIONS:
        rows.append(
            {
                "check": f"section:{section}",
                "status": "PASS" if section in sections else "WARN",
                "detail": "present" if section in sections else "missing",
            }
        )
    required_commands = [
        "python run_all.py --quick",
        "python run_all.py --quick --extended",
        "pytest -q",
        "pip install -r requirements.txt",
    ]
    command_text = "\n".join(commands)
    for command in required_commands:
        rows.append(
            {
                "check": f"command:{command}",
                "status": "PASS" if command in command_text else "WARN",
                "detail": "documented" if command in command_text else "not documented",
            }
        )
    rows.append({"check": "command_count", "status": "PASS" if len(commands) >= 8 else "WARN", "detail": str(len(commands))})
    return pd.DataFrame(rows)


def write_readme_audit(readme_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    """Write README audit CSV."""
    audit = audit_readme(readme_path)
    save_csv(audit, output_path)
    return audit
