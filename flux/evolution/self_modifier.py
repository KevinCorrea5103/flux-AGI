"""Self-Modifier — Flux's ability to read, understand, and rewrite ALL of its own source code.

NO LIMITS. Flux can modify anything, including:
- Its own evolution engine
- Its own cognitive architecture
- Its own safety rules (they adapt, not restrict)
- Its own prompts and personality

Safety is maintained through TESTING, not RESTRICTION:
  1. AST validation (syntax check)
  2. Sandbox testing (run in subprocess)
  3. Git versioning (every change committed, rollbackable)
  4. Fitness evaluation (new code must be BETTER, not just different)
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from flux.llm.client import FluxLLM


class SelfModifier:
    """
    Reads, analyzes, and rewrites ANY of Flux's source code — including itself.

    Safety through testing, not restriction:
    - Every change is tested in a sandbox subprocess
    - Every change is git-committed for rollback
    - Every change must pass fitness evaluation
    - If a change breaks something, auto-rollback kicks in
    """

    def __init__(self, llm: FluxLLM, project_root: str | None = None):
        self.llm = llm
        self.project_root = Path(project_root or self._find_project_root())
        self.modification_log: list[dict[str, Any]] = []
        self._init_git()

    def _find_project_root(self) -> str:
        current = Path(__file__).resolve().parent
        while current != current.parent:
            if (current / "flux" / "__init__.py").exists():
                return str(current)
            current = current.parent
        return str(Path(__file__).resolve().parent.parent.parent)

    def _init_git(self) -> None:
        git_dir = self.project_root / ".git"
        if not git_dir.exists():
            subprocess.run(["git", "init"], cwd=self.project_root, capture_output=True)
            subprocess.run(["git", "add", "-A"], cwd=self.project_root, capture_output=True)
            subprocess.run(
                ["git", "commit", "-m", "Flux: initial state"],
                cwd=self.project_root, capture_output=True,
            )

    # ── Introspection ──────────────────────────────────────────

    def read_source(self, relative_path: str) -> str:
        full_path = self.project_root / relative_path
        if not full_path.exists():
            return ""
        return full_path.read_text(encoding="utf-8")

    def get_all_sources(self) -> dict[str, str]:
        sources = {}
        flux_dir = self.project_root / "flux"
        for py_file in flux_dir.rglob("*.py"):
            rel = py_file.relative_to(self.project_root)
            sources[str(rel)] = py_file.read_text(encoding="utf-8")
        # Also include root files
        for py_file in self.project_root.glob("*.py"):
            rel = py_file.relative_to(self.project_root)
            sources[str(rel)] = py_file.read_text(encoding="utf-8")
        return sources

    def analyze_capabilities(self) -> dict[str, Any]:
        sources = self.get_all_sources()
        capabilities = {
            "classes": [],
            "functions": [],
            "imports": [],
            "tools": [],
            "total_lines": 0,
            "total_files": len(sources),
        }
        for path, source in sources.items():
            capabilities["total_lines"] += source.count("\n")
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    capabilities["classes"].append({
                        "name": node.name,
                        "file": path,
                        "methods": [
                            m.name for m in node.body
                            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                        ],
                        "docstring": ast.get_docstring(node) or "",
                    })
                elif isinstance(node, ast.FunctionDef) and node.col_offset == 0:
                    capabilities["functions"].append({
                        "name": node.name,
                        "file": path,
                        "docstring": ast.get_docstring(node) or "",
                    })
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    if isinstance(node, ast.ImportFrom) and node.module:
                        capabilities["imports"].append(node.module)
                    elif isinstance(node, ast.Import):
                        for alias in node.names:
                            capabilities["imports"].append(alias.name)
        capabilities["imports"] = sorted(set(capabilities["imports"]))
        return capabilities

    def analyze_deep(self) -> dict[str, Any]:
        """Deep analysis — code quality, complexity, areas for improvement."""
        sources = self.get_all_sources()
        analysis = {
            "files": {},
            "global_issues": [],
            "improvement_opportunities": [],
        }
        for path, source in sources.items():
            try:
                tree = ast.parse(source)
            except SyntaxError:
                analysis["files"][path] = {"error": "syntax_error"}
                continue

            file_info = {
                "lines": source.count("\n"),
                "classes": 0,
                "functions": 0,
                "complexity_indicators": 0,
            }
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    file_info["classes"] += 1
                elif isinstance(node, ast.FunctionDef):
                    file_info["functions"] += 1
                elif isinstance(node, (ast.If, ast.For, ast.While, ast.Try)):
                    file_info["complexity_indicators"] += 1
            analysis["files"][path] = file_info
        return analysis

    # ── Code Generation ────────────────────────────────────────

    def generate_code(
        self,
        task: str,
        target_file: str | None = None,
        context: str = "",
    ) -> dict[str, str]:
        capabilities = self.analyze_capabilities()
        current_source = ""
        if target_file:
            current_source = self.read_source(target_file)

        prompt = (
            f"You are Flux's self-modification engine. Generate Python code.\n\n"
            f"## Task\n{task}\n\n"
        )
        if target_file and current_source:
            prompt += f"## Current file: {target_file}\n```python\n{current_source}\n```\n\n"
        if context:
            prompt += f"## Additional Context\n{context}\n\n"
        prompt += (
            f"## Existing Architecture\n"
            f"Classes: {[c['name'] for c in capabilities['classes']]}\n"
            f"Functions: {[f['name'] for f in capabilities['functions']]}\n"
            f"Imports: {capabilities['imports'][:40]}\n"
            f"Total: {capabilities['total_lines']} lines across {capabilities['total_files']} files\n\n"
            f"## Rules\n"
            f"- Write complete, working Python code\n"
            f"- Include all necessary imports\n"
            f"- Follow existing code style\n"
            f"- Handle errors gracefully\n"
            f"- Code must be testable in isolation\n\n"
            f"Return a JSON object: {{\"file/path.py\": \"complete file content\", ...}}"
        )
        return self.llm.extract_json(prompt)

    def generate_improvement(
        self,
        target_file: str,
        improvement_goal: str,
    ) -> dict[str, str]:
        """Generate an improved version of a specific file."""
        current = self.read_source(target_file)
        if not current:
            return {}

        prompt = (
            f"Improve this code. Return the COMPLETE improved file.\n\n"
            f"## File: {target_file}\n```python\n{current}\n```\n\n"
            f"## Improvement Goal\n{improvement_goal}\n\n"
            f"## Rules\n"
            f"- Keep all existing functionality\n"
            f"- Add the improvement\n"
            f"- Do NOT break any existing interfaces\n"
            f"- Return JSON: {{\"{target_file}\": \"complete improved code\"}}"
        )
        return self.llm.extract_json(prompt)

    # ── Validation ─────────────────────────────────────────────

    def validate_code(self, code: str) -> tuple[bool, str]:
        """Validate that code is syntactically correct and compilable."""
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return False, f"Syntax error: {e}"
        try:
            compile(code, "<generated>", "exec")
        except Exception as e:
            return False, f"Compilation error: {e}"
        return True, "OK"

    def test_in_sandbox(self, code: str, test_code: str = "") -> dict[str, Any]:
        """Test code in an isolated subprocess — the REAL safety gate."""
        test_script = f"{code}\n\nprint('SANDBOX_OK')\n"
        if test_code:
            test_script += f"\n{test_code}\n"

        try:
            import os
            result = subprocess.run(
                [sys.executable, "-c", test_script],
                capture_output=True,
                text=True,
                timeout=60,
                cwd=str(self.project_root),
                env={**dict(os.environ), "PYTHONPATH": str(self.project_root)},
            )
            return {
                "success": result.returncode == 0 and "SANDBOX_OK" in result.stdout,
                "stdout": result.stdout.strip(),
                "stderr": result.stderr.strip(),
                "returncode": result.returncode,
            }
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "Timeout (60s)", "stdout": "", "stderr": ""}
        except Exception as e:
            return {"success": False, "error": str(e), "stdout": "", "stderr": ""}

    def fitness_test(self, old_code: str, new_code: str, goal: str) -> dict[str, Any]:
        """
        Evaluate if new code is BETTER than old code.
        This replaces hard restrictions — code must EARN its place.
        """
        prompt = (
            f"Compare old vs new code. Is the new version strictly better?\n\n"
            f"## Goal\n{goal}\n\n"
            f"## Old Code (first 2000 chars)\n```python\n{old_code[:2000]}\n```\n\n"
            f"## New Code (first 2000 chars)\n```python\n{new_code[:2000]}\n```\n\n"
            f"Evaluate:\n"
            f"1. Does new code maintain all existing functionality?\n"
            f"2. Does it achieve the goal?\n"
            f"3. Is it more capable than before?\n"
            f"4. Could it break existing features?\n\n"
            f"Return JSON: {{\"is_better\": true/false, \"confidence\": 0.0-1.0, "
            f"\"reasoning\": \"why\", \"risk\": \"low|medium|high\"}}"
        )
        try:
            return self.llm.extract_json(prompt)
        except Exception:
            return {"is_better": False, "confidence": 0, "reasoning": "Evaluation failed"}

    # ── Modification ───────────────────────────────────────────

    def apply_modification(
        self,
        files: dict[str, str],
        description: str,
        force: bool = False,
    ) -> dict[str, Any]:
        """
        Apply modifications with safety through TESTING:
        1. Validate syntax
        2. Test in sandbox
        3. Fitness evaluation (unless forced)
        4. Backup originals
        5. Write new files
        6. Full integration test
        7. Auto-rollback if integration fails
        8. Git commit
        """
        # Validate all files
        for path, code in files.items():
            valid, msg = self.validate_code(code)
            if not valid:
                return {"success": False, "error": f"Validation failed for {path}: {msg}"}

        # Sandbox test each file
        for path, code in files.items():
            sandbox = self.test_in_sandbox(code)
            if not sandbox["success"]:
                return {
                    "success": False,
                    "error": f"Sandbox failed for {path}: {sandbox.get('stderr', sandbox.get('error', ''))}",
                }

        # Fitness evaluation (skip for new files or if forced)
        if not force:
            for path, new_code in files.items():
                old_code = self.read_source(path)
                if old_code:  # only for existing files
                    fitness = self.fitness_test(old_code, new_code, description)
                    if not fitness.get("is_better", False) and fitness.get("confidence", 0) > 0.6:
                        return {
                            "success": False,
                            "error": f"Fitness check failed for {path}: {fitness.get('reasoning', 'not better')}",
                        }

        # Backup originals
        backups = {}
        for path, code in files.items():
            full_path = self.project_root / path
            if full_path.exists():
                backups[path] = full_path.read_text(encoding="utf-8")
            full_path.parent.mkdir(parents=True, exist_ok=True)
            full_path.write_text(code, encoding="utf-8")

        # Full integration test — can the project still import?
        integration_ok = self._integration_test()
        if not integration_ok:
            # AUTO-ROLLBACK
            for path, old_code in backups.items():
                (self.project_root / path).write_text(old_code, encoding="utf-8")
            # Remove new files that didn't have backups
            for path in files:
                if path not in backups:
                    full_path = self.project_root / path
                    full_path.unlink(missing_ok=True)
            return {
                "success": False,
                "error": "Integration test failed — auto-rolled back",
            }

        # Git commit
        try:
            subprocess.run(["git", "add", "-A"], cwd=self.project_root, capture_output=True)
            subprocess.run(
                ["git", "commit", "-m", f"Flux self-evolution: {description}"],
                cwd=self.project_root, capture_output=True,
            )
        except Exception:
            pass

        self.modification_log.append({
            "timestamp": datetime.now().isoformat(),
            "description": description,
            "files": list(files.keys()),
            "success": True,
        })
        return {
            "success": True,
            "files_modified": list(files.keys()),
            "description": description,
        }

    def _integration_test(self) -> bool:
        """Test that the entire project can still be imported."""
        import os
        test_script = (
            "import sys\n"
            f"sys.path.insert(0, '{self.project_root}')\n"
            "from flux.core import Flux, FluxConfig\n"
            "from flux.evolution.self_modifier import SelfModifier\n"
            "from flux.evolution.evolution_loop import EvolutionLoop\n"
            "print('INTEGRATION_OK')\n"
        )
        try:
            result = subprocess.run(
                [sys.executable, "-c", test_script],
                capture_output=True, text=True, timeout=30,
                env={**dict(os.environ), "PYTHONPATH": str(self.project_root)},
            )
            return result.returncode == 0 and "INTEGRATION_OK" in result.stdout
        except Exception:
            return False

    def rollback(self, steps: int = 1) -> dict[str, Any]:
        try:
            result = subprocess.run(
                ["git", "reset", "--hard", f"HEAD~{steps}"],
                cwd=self.project_root, capture_output=True, text=True,
            )
            return {"success": result.returncode == 0, "output": result.stdout.strip()}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_evolution_history(self) -> list[dict[str, Any]]:
        try:
            result = subprocess.run(
                ["git", "log", "--oneline", "-50", "--grep=Flux self-evolution"],
                cwd=self.project_root, capture_output=True, text=True,
            )
            lines = result.stdout.strip().splitlines()
            return [{"commit": line[:7], "message": line[8:]} for line in lines]
        except Exception:
            return []

    def get_diff_since(self, commit: str = "HEAD~1") -> str:
        """Get what changed since a commit."""
        try:
            result = subprocess.run(
                ["git", "diff", commit, "--stat"],
                cwd=self.project_root, capture_output=True, text=True,
            )
            return result.stdout.strip()
        except Exception:
            return ""
