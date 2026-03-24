"""System Tools — gives Flux full control over the local machine.

Flux can:
- Open any app, file, or URL
- Control the desktop (notifications, clipboard)
- Run AppleScript for deep macOS integration
- Launch processes
- Get system info
"""

from __future__ import annotations

import subprocess
import platform
from typing import Any

from flux.tools.registry import Tool


def open_url(url: str) -> str:
    """Open a URL in the default browser."""
    try:
        subprocess.Popen(["open", url])
        return f"Opened: {url}"
    except Exception as e:
        return f"Failed to open URL: {e}"


def open_file(path: str) -> str:
    """Open any file or folder with its default application."""
    try:
        subprocess.Popen(["open", path])
        return f"Opened: {path}"
    except Exception as e:
        return f"Failed to open: {e}"


def open_app(app_name: str) -> str:
    """Open a macOS application by name."""
    try:
        subprocess.Popen(["open", "-a", app_name])
        return f"Opened app: {app_name}"
    except Exception as e:
        return f"Failed to open app: {e}"


def run_applescript(script: str) -> str:
    """Run an AppleScript command — deep macOS integration."""
    try:
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True, text=True, timeout=15,
        )
        if result.returncode == 0:
            return result.stdout.strip() or "OK"
        return f"AppleScript error: {result.stderr.strip()}"
    except subprocess.TimeoutExpired:
        return "AppleScript timed out"
    except Exception as e:
        return f"AppleScript failed: {e}"


def notify(title: str, message: str) -> str:
    """Show a macOS notification."""
    script = f'display notification "{message}" with title "{title}"'
    return run_applescript(script)


def say(text: str, voice: str = "") -> str:
    """Speak text using macOS text-to-speech."""
    cmd = ["say"]
    if voice:
        cmd.extend(["-v", voice])
    cmd.append(text)
    try:
        subprocess.Popen(cmd)
        return f"Speaking: {text[:50]}..."
    except Exception as e:
        return f"TTS failed: {e}"


def clipboard_copy(text: str) -> str:
    """Copy text to the system clipboard."""
    try:
        process = subprocess.Popen(["pbcopy"], stdin=subprocess.PIPE)
        process.communicate(text.encode("utf-8"))
        return "Copied to clipboard"
    except Exception as e:
        return f"Clipboard failed: {e}"


def clipboard_paste() -> str:
    """Get text from the system clipboard."""
    try:
        result = subprocess.run(["pbpaste"], capture_output=True, text=True, timeout=5)
        return result.stdout
    except Exception as e:
        return f"Clipboard read failed: {e}"


def system_info() -> str:
    """Get system information."""
    info = {
        "os": platform.system(),
        "version": platform.mac_ver()[0],
        "machine": platform.machine(),
        "processor": platform.processor(),
        "hostname": platform.node(),
        "python": platform.python_version(),
    }
    return "\n".join(f"{k}: {v}" for k, v in info.items())


def list_running_apps() -> str:
    """List all running applications."""
    script = (
        'tell application "System Events" to get the name of '
        'every process whose background only is false'
    )
    return run_applescript(script)


def register_system_tools(registry: Any) -> None:
    """Register all system interaction tools."""
    registry.register(Tool(
        name="open_url",
        description="Open a URL in the default browser.",
        parameters={"url": "URL to open"},
        fn=open_url,
        category="system",
    ))
    registry.register(Tool(
        name="open_file",
        description="Open any file or folder with its default application.",
        parameters={"path": "Path to file or folder"},
        fn=open_file,
        category="system",
    ))
    registry.register(Tool(
        name="open_app",
        description="Open a macOS application by name (e.g. 'Safari', 'Finder', 'Terminal').",
        parameters={"app_name": "Application name"},
        fn=open_app,
        category="system",
    ))
    registry.register(Tool(
        name="applescript",
        description="Run an AppleScript command for deep macOS integration.",
        parameters={"script": "AppleScript code to execute"},
        fn=run_applescript,
        category="system",
    ))
    registry.register(Tool(
        name="notify",
        description="Show a macOS desktop notification.",
        parameters={"title": "Notification title", "message": "Notification body"},
        fn=notify,
        category="system",
    ))
    registry.register(Tool(
        name="say",
        description="Speak text aloud using macOS text-to-speech.",
        parameters={"text": "Text to speak", "voice": "Voice name (optional)"},
        fn=say,
        category="system",
    ))
    registry.register(Tool(
        name="clipboard_copy",
        description="Copy text to the system clipboard.",
        parameters={"text": "Text to copy"},
        fn=clipboard_copy,
        category="system",
    ))
    registry.register(Tool(
        name="clipboard_paste",
        description="Get the current text from the system clipboard.",
        parameters={},
        fn=clipboard_paste,
        category="system",
    ))
    registry.register(Tool(
        name="system_info",
        description="Get system information (OS, version, hardware).",
        parameters={},
        fn=system_info,
        category="system",
    ))
    registry.register(Tool(
        name="list_running_apps",
        description="List all currently running applications.",
        parameters={},
        fn=list_running_apps,
        category="system",
    ))
