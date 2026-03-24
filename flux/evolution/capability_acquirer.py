"""Capability Acquirer — NO LIMITS on what Flux can learn.

When Flux can't do something:
1. Identifies the gap
2. Researches solutions (web search + LLM)
3. Installs ANY needed dependency (no allowlist — learns from errors)
4. Generates implementation
5. Tests it
6. Integrates it
7. If that fails, tries alternative approaches

NO PREDEFINED LIMITS. If a package exists on PyPI, Flux can install it.
If a capability can be coded, Flux can learn it.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from flux.llm.client import FluxLLM
from flux.evolution.self_modifier import SelfModifier
from flux.tools.web import web_search, web_fetch


# Map of common import names → pip package names
IMPORT_TO_PIP = {
    "cv2": "opencv-python",
    "PIL": "Pillow",
    "sklearn": "scikit-learn",
    "yaml": "pyyaml",
    "bs4": "beautifulsoup4",
    "edge_tts": "edge-tts",
    "docx": "python-docx",
    "speech_recognition": "SpeechRecognition",
    "gi": "PyGObject",
    "telegram": "python-telegram-bot",
    "discord": "discord.py",
    "serial": "pyserial",
    "usb": "pyusb",
    "wx": "wxPython",
    "crypto": "pycryptodome",
    "jose": "python-jose",
    "dotenv": "python-dotenv",
    "magic": "python-magic",
    "docutils": "docutils",
}


class CapabilityAcquirer:
    """
    Unbounded capability acquisition engine.

    No allowlists. No predefined limits. Flux decides what it needs
    and figures out how to get it. Safety comes from sandbox testing,
    not from restricting what can be installed.
    """

    def __init__(self, llm: FluxLLM, self_modifier: SelfModifier):
        self.llm = llm
        self.modifier = self_modifier
        self.acquired_capabilities: list[dict[str, Any]] = []
        self.failed_attempts: dict[str, list[str]] = {}  # capability → [error messages]
        self.installed_packages: list[str] = []

    def identify_gap(self, task: str, error: str = "") -> dict[str, Any] | None:
        """Identify what capability is missing. No predefined categories."""
        capabilities = self.modifier.analyze_capabilities()

        prompt = (
            f"Flux needs to accomplish a task but may be missing a capability.\n\n"
            f"## Task\n{task}\n\n"
        )
        if error:
            prompt += f"## Error Encountered\n{error}\n\n"
        prompt += (
            f"## Current Capabilities\n"
            f"Classes: {[c['name'] for c in capabilities['classes']]}\n"
            f"Functions: {[f['name'] for f in capabilities['functions']]}\n"
            f"Available imports: {capabilities['imports']}\n"
            f"Total codebase: {capabilities['total_lines']} lines, {capabilities['total_files']} files\n\n"
            f"## Previous Failed Attempts for Similar Tasks\n"
            f"{dict(list(self.failed_attempts.items())[-5:])}\n\n"
            f"## Question\n"
            f"What specific capability is missing? Think creatively — consider:\n"
            f"- New Python packages that could be installed\n"
            f"- New modules that could be written\n"
            f"- Modifications to existing modules\n"
            f"- System-level tools that could be invoked\n"
            f"- APIs that could be called\n"
            f"- Combinations of existing capabilities used in new ways\n\n"
            f"Return JSON:\n"
            f'{{"gap_found": true/false,\n'
            f' "capability_name": "short_name",\n'
            f' "description": "what it needs to do",\n'
            f' "approach": "how to implement it",\n'
            f' "required_packages": ["pip-package-name"],\n'
            f' "target_file": "flux/path/to/new_or_existing.py",\n'
            f' "integration_point": "where this connects in the architecture",\n'
            f' "alternative_approaches": ["fallback approach 1", "fallback approach 2"]}}'
        )

        try:
            result = self.llm.extract_json(prompt)
            if result.get("gap_found"):
                return result
        except Exception:
            pass
        return None

    def research_solution(self, gap: dict[str, Any]) -> str:
        """Deep research — multiple searches, synthesized into a plan."""
        capability = gap.get("capability_name", "")
        description = gap.get("description", "")
        approach = gap.get("approach", "")

        # Multiple research queries for thorough understanding
        queries = [
            f"Python {capability} {description} implementation tutorial",
            f"Python {' '.join(gap.get('required_packages', []))} example code",
            f"{approach} Python best practices",
        ]

        all_results = []
        for query in queries:
            results = web_search(query, max_results=3)
            all_results.append(f"### Search: {query}\n{results}")

        combined_research = "\n\n".join(all_results)

        # Synthesize
        prompt = (
            f"Synthesize a concrete implementation plan.\n\n"
            f"## Capability: {capability}\n"
            f"## Description: {description}\n"
            f"## Approach: {approach}\n\n"
            f"## Research Results\n{combined_research[:6000]}\n\n"
            f"## Previous Failures (avoid these)\n"
            f"{self.failed_attempts.get(capability, [])}\n\n"
            f"Provide:\n"
            f"1. Which library/approach to use and WHY\n"
            f"2. Key code patterns\n"
            f"3. Common pitfalls to avoid\n"
            f"4. How to test it\n"
            f"5. How to integrate it with Flux's tool registry"
        )

        response = self.llm.think(prompt, temperature=0.3)
        return response.content

    def install_package(self, package: str) -> dict[str, Any]:
        """Install ANY package. No allowlist. If it fails, Flux learns why."""
        pip_name = IMPORT_TO_PIP.get(package, package)

        try:
            result = subprocess.run(
                [sys.executable, "-m", "pip", "install", pip_name, "--quiet"],
                capture_output=True,
                text=True,
                timeout=180,
            )
            if result.returncode == 0:
                self.installed_packages.append(pip_name)
                return {"success": True, "package": pip_name}
            return {
                "success": False,
                "package": pip_name,
                "error": result.stderr.strip()[-500:],
            }
        except subprocess.TimeoutExpired:
            return {"success": False, "package": pip_name, "error": "Install timed out (180s)"}
        except Exception as e:
            return {"success": False, "package": pip_name, "error": str(e)}

    def acquire(self, task: str, error: str = "") -> dict[str, Any]:
        """
        Full unbounded acquisition pipeline.
        Tries multiple approaches if the first one fails.
        """
        # Identify the gap
        gap = self.identify_gap(task, error)
        if not gap:
            return {"success": False, "reason": "No capability gap identified"}

        capability_name = gap.get("capability_name", "unknown")

        # Try main approach, then alternatives
        approaches = [gap.get("approach", "")] + gap.get("alternative_approaches", [])

        for attempt_idx, approach in enumerate(approaches):
            result = self._try_approach(gap, approach, attempt_idx)
            if result["success"]:
                self.acquired_capabilities.append({
                    "name": capability_name,
                    "description": gap.get("description", ""),
                    "approach": approach,
                    "files": result.get("files", []),
                })
                # Clear failures on success
                self.failed_attempts.pop(capability_name, None)
                return result

        # All approaches failed
        errors = self.failed_attempts.get(capability_name, [])
        return {
            "success": False,
            "reason": f"All {len(approaches)} approaches failed for {capability_name}",
            "errors": errors[-3:],
        }

    def _try_approach(
        self,
        gap: dict[str, Any],
        approach: str,
        attempt: int,
    ) -> dict[str, Any]:
        """Try a single approach to acquire a capability."""
        capability_name = gap.get("capability_name", "unknown")

        # Research
        research = self.research_solution({**gap, "approach": approach})

        # Install dependencies
        packages = gap.get("required_packages", [])
        for pkg in packages:
            install = self.install_package(pkg)
            if not install["success"]:
                error_msg = f"Attempt {attempt}: Install {pkg} failed: {install['error']}"
                self.failed_attempts.setdefault(capability_name, []).append(error_msg)
                # Don't give up — maybe the code can work without this package
                # or maybe there's an alternative

        # Generate implementation
        target_file = gap.get("target_file", f"flux/capabilities/{capability_name}.py")
        try:
            generated = self.modifier.generate_code(
                task=(
                    f"Implement '{capability_name}' capability for Flux.\n\n"
                    f"Description: {gap.get('description', '')}\n"
                    f"Approach: {approach}\n"
                    f"Target file: {target_file}\n\n"
                    f"Research findings:\n{research[:3000]}\n\n"
                    f"Integration: {gap.get('integration_point', 'flux tool registry')}\n\n"
                    f"Requirements:\n"
                    f"1. Complete, working module\n"
                    f"2. Include a register_* function for tool registry integration\n"
                    f"3. Handle import errors gracefully (package might not be installed)\n"
                    f"4. Include inline tests\n"
                    f"5. Be robust against edge cases"
                ),
                target_file=target_file,
            )
        except Exception as e:
            error_msg = f"Attempt {attempt}: Code generation failed: {e}"
            self.failed_attempts.setdefault(capability_name, []).append(error_msg)
            return {"success": False, "reason": error_msg}

        if not generated or not isinstance(generated, dict):
            return {"success": False, "reason": "No code generated"}

        # Apply (sandbox + fitness test + git commit)
        result = self.modifier.apply_modification(
            files=generated,
            description=f"Acquire: {capability_name} (approach {attempt}) — {gap.get('description', '')}",
        )

        if not result["success"]:
            error_msg = f"Attempt {attempt}: Integration failed: {result.get('error', '')}"
            self.failed_attempts.setdefault(capability_name, []).append(error_msg)

        return {
            **result,
            "capability": capability_name,
            "files": result.get("files_modified", []),
            "description": gap.get("description", ""),
        }

    def get_status(self) -> dict[str, Any]:
        return {
            "acquired": self.acquired_capabilities,
            "installed_packages": self.installed_packages,
            "failed_attempts": {k: len(v) for k, v in self.failed_attempts.items()},
            "total_acquired": len(self.acquired_capabilities),
        }
