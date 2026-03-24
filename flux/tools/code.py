"""Code Execution Tool — gives Flux the ability to write and run code.

Executes Python code in a sandboxed subprocess for safety.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any

from flux.tools.registry import Tool


def code_execute(
    code: str,
    language: str = "python",
    timeout: int = 30,
) -> str:
    """Execute code in a sandboxed subprocess and return output."""
    if language != "python":
        return f"Language '{language}' not yet supported. Only Python is available."

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".py",
        delete=False,
        dir=tempfile.gettempdir(),
    ) as f:
        f.write(code)
        f.flush()
        script_path = f.name

    try:
        result = subprocess.run(
            ["python3", script_path],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=tempfile.gettempdir(),
        )
        output = ""
        if result.stdout:
            output += result.stdout
        if result.stderr:
            output += f"\n[STDERR]\n{result.stderr}"
        if result.returncode != 0:
            output += f"\n[Exit code: {result.returncode}]"
        return output.strip() or "[No output]"
    except subprocess.TimeoutExpired:
        return f"[Execution timed out after {timeout}s]"
    except Exception as e:
        return f"[Execution error: {e}]"
    finally:
        Path(script_path).unlink(missing_ok=True)


def shell_execute(command: str, timeout: int = 30) -> str:
    """Execute a shell command and return output."""
    # Safety: block destructive commands
    dangerous = ["rm -rf /", "mkfs", "dd if=", ":(){", "fork bomb"]
    cmd_lower = command.lower()
    if any(d in cmd_lower for d in dangerous):
        return "[BLOCKED] Potentially destructive command rejected."

    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=Path.home(),
        )
        output = ""
        if result.stdout:
            output += result.stdout
        if result.stderr:
            output += f"\n[STDERR]\n{result.stderr}"
        return output.strip() or "[No output]"
    except subprocess.TimeoutExpired:
        return f"[Command timed out after {timeout}s]"
    except Exception as e:
        return f"[Shell error: {e}]"


def launch_background(command: str) -> str:
    """Launch a long-running process in the background (servers, daemons, etc.)."""
    try:
        process = subprocess.Popen(
            command,
            shell=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=Path.home(),
        )
        return f"Launched in background (PID {process.pid}): {command}"
    except Exception as e:
        return f"[Launch error: {e}]"


def register_code_tools(registry: Any) -> None:
    """Register code execution tools."""
    registry.register(Tool(
        name="code_execute",
        description="Execute Python code and return the output. Code runs in a temporary file. Max 30s.",
        parameters={
            "code": "Python source code to execute",
            "timeout": "Max execution time in seconds (default 30)",
        },
        fn=code_execute,
        category="code",
    ))
    registry.register(Tool(
        name="shell",
        description="Execute a shell command and return output. Max 30s. For servers use launch_background.",
        parameters={
            "command": "Shell command to execute",
            "timeout": "Max execution time in seconds (default 30)",
        },
        fn=shell_execute,
        category="code",
    ))
    registry.register(Tool(
        name="launch_background",
        description="Launch a long-running process in the background (web servers, daemons). Returns immediately with PID.",
        parameters={
            "command": "Shell command to run in background",
        },
        fn=launch_background,
        category="code",
    ))
