"""Filesystem Tools — gives Flux the ability to read, write, and explore files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flux.tools.registry import Tool


def file_read(path: str, max_lines: int = 500) -> str:
    """Read a file and return its contents."""
    p = Path(path).expanduser()
    if not p.exists():
        return f"File not found: {path}"
    if not p.is_file():
        return f"Not a file: {path}"
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        if len(lines) > max_lines:
            text = "\n".join(lines[:max_lines]) + f"\n\n[... truncated at {max_lines} lines]"
        return text
    except Exception as e:
        return f"Error reading file: {e}"


def file_write(path: str, content: str) -> str:
    """Write content to a file, creating directories if needed."""
    p = Path(path).expanduser()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"Written {len(content)} bytes to {path}"
    except Exception as e:
        return f"Error writing file: {e}"


def file_list(path: str = ".", pattern: str = "*", recursive: bool = False) -> str:
    """List files in a directory."""
    p = Path(path).expanduser()
    if not p.exists():
        return f"Directory not found: {path}"
    if not p.is_dir():
        return f"Not a directory: {path}"

    try:
        if recursive:
            files = sorted(p.rglob(pattern))
        else:
            files = sorted(p.glob(pattern))

        entries = []
        for f in files[:100]:  # limit output
            size = f.stat().st_size if f.is_file() else 0
            kind = "dir" if f.is_dir() else "file"
            entries.append(f"[{kind}] {f.relative_to(p)} ({size:,} bytes)")

        if not entries:
            return "No matching files found."
        result = "\n".join(entries)
        if len(files) > 100:
            result += f"\n\n[... and {len(files) - 100} more]"
        return result
    except Exception as e:
        return f"Error listing directory: {e}"


def register_filesystem_tools(registry: Any) -> None:
    """Register filesystem tools."""
    registry.register(Tool(
        name="file_read",
        description="Read the contents of a file.",
        parameters={"path": "File path to read", "max_lines": "Max lines to read (default 500)"},
        fn=file_read,
        category="filesystem",
    ))
    registry.register(Tool(
        name="file_write",
        description="Write content to a file. Creates directories if needed.",
        parameters={"path": "File path to write", "content": "Content to write"},
        fn=file_write,
        category="filesystem",
    ))
    registry.register(Tool(
        name="file_list",
        description="List files in a directory with optional glob pattern.",
        parameters={
            "path": "Directory path (default: current)",
            "pattern": "Glob pattern (default: *)",
            "recursive": "Search recursively (default: false)",
        },
        fn=file_list,
        category="filesystem",
    ))
