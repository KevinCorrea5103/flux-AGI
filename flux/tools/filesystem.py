"""Filesystem Tools — gives Flux the ability to read, write, and explore files."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional, Set

from flux.tools.registry import Tool


class SafeFileSystem:
    """Provides safe file operations with path validation and sandboxing."""
    
    def __init__(self, allowed_paths: Optional[Set[str]] = None):
        """Initialize with optional allowed paths for sandboxing.
        
        Args:
            allowed_paths: Set of allowed directory paths. If None, uses current directory.
        """
        if allowed_paths is None:
            # Default to current working directory
            self.allowed_paths = {os.getcwd()}
        else:
            # Resolve and store allowed paths
            self.allowed_paths = {str(Path(p).resolve()) for p in allowed_paths}
    
    def _is_path_allowed(self, path: Path) -> bool:
        """Check if a path is within allowed directories."""
        try:
            resolved_path = path.resolve()
            path_str = str(resolved_path)
            
            # Check if the path is within any allowed directory
            for allowed in self.allowed_paths:
                if path_str.startswith(allowed):
                    return True
            return False
        except Exception:
            return False
    
    def _validate_path(self, path: str, operation: str) -> tuple[Optional[Path], Optional[str]]:
        """Validate and resolve a path, returning (Path, error_message)."""
        try:
            p = Path(path).expanduser()
            
            # Check if path is allowed
            if not self._is_path_allowed(p):
                return None, f"Access denied: {path} is outside allowed directories"
            
            # Additional validation for write operations
            if operation == "write":
                # Check parent directory
                parent = p.parent
                if not self._is_path_allowed(parent):
                    return None, f"Access denied: Cannot create file in {parent}"
            
            return p, None
        except Exception as e:
            return None, f"Invalid path: {e}"
    
    def read_file(self, path: str, max_lines: int = 500) -> str:
        """Read a file and return its contents."""
        p, error = self._validate_path(path, "read")
        if error:
            return error
        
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
    
    def write_file(self, path: str, content: str) -> str:
        """Write content to a file, creating directories if needed."""
        p, error = self._validate_path(path, "write")
        if error:
            return error
        
        try:
            # Ensure parent directory exists and is allowed
            parent = p.parent
            if not self._is_path_allowed(parent):
                return f"Access denied: Cannot create directories outside allowed paths"
            
            parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            return f"Written {len(content)} bytes to {path}"
        except Exception as e:
            return f"Error writing file: {e}"
    
    def list_directory(self, path: str = ".", pattern: str = "*", recursive: bool = False) -> str:
        """List files in a directory."""
        p, error = self._validate_path(path, "read")
        if error:
            return error
        
        if not p.exists():
            return f"Directory not found: {path}"
        if not p.is_dir():
            return f"Not a directory: {path}"
        
        try:
            if recursive:
                files = sorted(p.rglob(pattern))
            else:
                files = sorted(p.glob(pattern))
            
            # Filter out files outside allowed paths
            allowed_files = []
            for f in files:
                if self._is_path_allowed(f):
                    allowed_files.append(f)
            
            entries = []
            for f in allowed_files[:100]:  # limit output
                size = f.stat().st_size if f.is_file() else 0
                kind = "dir" if f.is_dir() else "file"
                entries.append(f"[{kind}] {f.relative_to(p)} ({size:,} bytes)")
            
            if not entries:
                return "No matching files found."
            result = "\n".join(entries)
            if len(allowed_files) > 100:
                result += f"\n\n[... and {len(allowed_files) - 100} more]"
            return result
        except Exception as e:
            return f"Error listing directory: {e}"
    
    def file_exists(self, path: str) -> str:
        """Check if a file or directory exists."""
        p, error = self._validate_path(path, "read")
        if error:
            return error
        
        if not p.exists():
            return f"Path does not exist: {path}"
        
        if p.is_file():
            size = p.stat().st_size
            return f"File exists: {path} ({size:,} bytes)"
        elif p.is_dir():
            item_count = len(list(p.iterdir()))
            return f"Directory exists: {path} ({item_count} items)"
        else:
            return f"Path exists but is neither file nor directory: {path}"


# Global instance for the tools
_safe_fs = SafeFileSystem()


def read_file(path: str, max_lines: int = 500) -> str:
    """Read a file and return its contents with safe path validation."""
    return _safe_fs.read_file(path, max_lines)


def write_file(path: str, content: str) -> str:
    """Write content to a file with safe path validation."""
    return _safe_fs.write_file(path, content)


def list_directory(path: str = ".", pattern: str = "*", recursive: bool = False) -> str:
    """List files in a directory with safe path validation."""
    return _safe_fs.list_directory(path, pattern, recursive)


def file_exists(path: str) -> str:
    """Check if a file or directory exists with safe path validation."""
    return _safe_fs.file_exists(path)


def set_allowed_paths(paths: Set[str]) -> None:
    """Set the allowed paths for file operations.
    
    Args:
        paths: Set of directory paths that are allowed for file operations.
    """
    global _safe_fs
    _safe_fs = SafeFileSystem(paths)


def register_filesystem_tools(registry: Any) -> None:
    """Register filesystem tools."""
    registry.register(Tool(
        name="read_file",
        description="Read the contents of a file with safe path validation.",
        parameters={"path": "File path to read", "max_lines": "Max lines to read (default 500)"},
        fn=read_file,
        category="filesystem",
    ))
    registry.register(Tool(
        name="write_file",
        description="Write content to a file with safe path validation. Creates directories if needed.",
        parameters={"path": "File path to write", "content": "Content to write"},
        fn=write_file,
        category="filesystem",
    ))
    registry.register(Tool(
        name="list_directory",
        description="List files in a directory with optional glob pattern and safe path validation.",
        parameters={
            "path": "Directory path (default: current)",
            "pattern": "Glob pattern (default: *)",
            "recursive": "Search recursively (default: false)",
        },
        fn=list_directory,
        category="filesystem",
    ))
    registry.register(Tool(
        name="file_exists",
        description="Check if a file or directory exists with safe path validation.",
        parameters={"path": "Path to check"},
        fn=file_exists,
        category="filesystem",
    ))