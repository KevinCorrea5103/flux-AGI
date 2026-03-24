"""Evolution Loop — UNBOUNDED autonomous self-improvement.

No predefined dimensions. No modification budget. No risk ceiling.
Flux discovers its own areas for improvement, sets its own goals,
and evolves its own evolution engine.

Key mechanisms:
1. SELF-DISCOVERY — analyzes itself to find improvement opportunities
2. GENETIC OPTIMIZATION — generates multiple variants, tests all, keeps the best
3. RECURSIVE EVOLUTION — the evolution engine can evolve itself
4. AUTONOMOUS GOALS — sets its own improvement objectives
5. EXPONENTIAL GROWTH — each improvement makes the next one easier
"""

from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from flux.llm.client import FluxLLM
from flux.evolution.self_modifier import SelfModifier
from flux.evolution.capability_acquirer import CapabilityAcquirer


@dataclass
class EvolutionMetrics:
    """Track evolution progress across all time."""
    generation: int = 0
    total_modifications: int = 0
    successful_modifications: int = 0
    failed_modifications: int = 0
    capabilities_acquired: int = 0
    total_improvements: list[dict[str, Any]] = field(default_factory=list)
    discovered_dimensions: list[dict[str, str]] = field(default_factory=list)
    autonomous_goals: list[dict[str, Any]] = field(default_factory=list)
    genetic_variants_tested: int = 0

    @property
    def success_rate(self) -> float:
        if self.total_modifications == 0:
            return 0.0
        return self.successful_modifications / self.total_modifications

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "total_modifications": self.total_modifications,
            "successful_modifications": self.successful_modifications,
            "failed_modifications": self.failed_modifications,
            "success_rate": f"{self.success_rate:.0%}",
            "capabilities_acquired": self.capabilities_acquired,
            "genetic_variants_tested": self.genetic_variants_tested,
            "discovered_dimensions": len(self.discovered_dimensions),
            "autonomous_goals_set": len(self.autonomous_goals),
            "recent_improvements": self.total_improvements[-10:],
        }


# Seed dimensions — Flux will discover more on its own
SEED_DIMENSIONS = [
    {
        "name": "capabilities",
        "description": "Add new tools, abilities, and integrations",
        "evaluation": "What can't Flux do yet that would be useful?",
    },
    {
        "name": "intelligence",
        "description": "Improve reasoning, planning, and problem-solving quality",
        "evaluation": "Where does Flux's thinking break down?",
    },
    {
        "name": "efficiency",
        "description": "Reduce token usage, speed up operations, add caching",
        "evaluation": "Where is Flux wasting resources?",
    },
    {
        "name": "robustness",
        "description": "Handle more edge cases, recover from more failures",
        "evaluation": "Where does Flux break under unusual inputs?",
    },
    {
        "name": "self_evolution",
        "description": "Improve the evolution engine itself — meta-evolution",
        "evaluation": "How can the self-improvement process itself be improved?",
    },
]


class EvolutionLoop:
    """
    Unbounded self-improvement engine with:
    - No predefined limits on what can be improved
    - Genetic optimization (multiple variants, keep best)
    - Recursive self-evolution (can improve its own evolution)
    - Autonomous goal generation
    - Exponential capability growth
    """

    def __init__(
        self,
        llm: FluxLLM,
        self_modifier: SelfModifier,
        acquirer: CapabilityAcquirer,
        data_dir: str = "./flux_data",
    ):
        self.llm = llm
        self.modifier = self_modifier
        self.acquirer = acquirer
        self.metrics = EvolutionMetrics()
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._running = False
        self._thread: threading.Thread | None = None
        self._load_state()

    def _load_state(self) -> None:
        state_file = self.data_dir / "evolution_state.json"
        if state_file.exists():
            try:
                data = json.loads(state_file.read_text())
                self.metrics.generation = data.get("generation", 0)
                self.metrics.total_modifications = data.get("total_modifications", 0)
                self.metrics.successful_modifications = data.get("successful_modifications", 0)
                self.metrics.failed_modifications = data.get("failed_modifications", 0)
                self.metrics.capabilities_acquired = data.get("capabilities_acquired", 0)
                self.metrics.genetic_variants_tested = data.get("genetic_variants_tested", 0)
                dd = data.get("discovered_dimensions", [])
                self.metrics.discovered_dimensions = dd if isinstance(dd, list) else []
                ag = data.get("autonomous_goals", [])
                self.metrics.autonomous_goals = ag if isinstance(ag, list) else []
            except Exception:
                pass

    def _save_state(self) -> None:
        state_file = self.data_dir / "evolution_state.json"
        state_file.write_text(json.dumps(self.metrics.to_dict(), indent=2))

    # ── Core Evolution ─────────────────────────────────────────

    def evolve_once(self, dimension: dict[str, str] | None = None) -> dict[str, Any]:
        """Run a single evolution cycle — no limits on what can change."""
        self.metrics.generation += 1

        # Pick or discover a dimension
        if dimension is None:
            dimension = self._pick_dimension()

        dim_name = dimension["name"]

        # Get current state
        sources = self.modifier.get_all_sources()
        source_summary = self._summarize_sources(sources)

        # Step 1: Identify what to improve (small JSON, no code)
        plan_prompt = (
            f"You are Flux's evolution engine. Identify ONE improvement.\n\n"
            f"## Dimension: {dim_name}\n"
            f"Goal: {dimension['description']}\n\n"
            f"## Current Codebase Summary\n{source_summary[:4000]}\n\n"
            f"## Recent Improvements\n{self.metrics.total_improvements[-3:]}\n\n"
            f"Pick ONE small, concrete improvement. Return JSON:\n"
            f'{{"improvement": "short description",\n'
            f' "target_file": "flux/path/to/file.py",\n'
            f' "what_to_change": "describe the specific change in 1-2 sentences",\n'
            f' "impact": "low|medium|high"}}'
        )

        try:
            plan = self.llm.extract_json(plan_prompt)
        except Exception as e:
            return {"success": False, "error": f"Planning failed: {e}", "dimension": dim_name}

        target_file = plan.get("target_file", "")
        if not target_file:
            return {"success": False, "error": "No target file", "dimension": dim_name}

        # Step 2: Generate the actual code change (separate call, no JSON wrapping)
        current_source = self.modifier.read_source(target_file)
        if not current_source:
            return {"success": False, "error": f"File not found: {target_file}", "dimension": dim_name}

        code_prompt = (
            f"Modify this file to implement the improvement.\n\n"
            f"## Improvement\n{plan.get('what_to_change', plan.get('improvement', ''))}\n\n"
            f"## Current File: {target_file}\n```python\n{current_source}\n```\n\n"
            f"Return ONLY the complete new file content. No JSON, no markdown fences, just Python code.\n"
            f"CRITICAL: You MUST return the ENTIRE file. Do NOT truncate or use '...' or comments like '# rest unchanged'. Every line must be present."
        )

        try:
            code_response = self.llm.think(code_prompt, temperature=0.3, max_tokens=16384)
            new_code = code_response.content.strip()
            # Strip markdown fences if present
            if new_code.startswith("```"):
                lines = new_code.split("\n")
                new_code = "\n".join(lines[1:])  # remove first line
                if new_code.endswith("```"):
                    new_code = new_code[:-3].strip()
        except Exception as e:
            return {"success": False, "error": f"Code generation failed: {e}", "dimension": dim_name}

        if not new_code or len(new_code) < 20:
            return {"success": False, "error": "Empty code generated", "dimension": dim_name}


        changes = {target_file: new_code}

        # Step 3: Apply
        self.metrics.total_modifications += 1
        result = self.modifier.apply_modification(
            files=changes,
            description=(
                f"Gen {self.metrics.generation} [{dim_name}]: "
                f"{plan.get('improvement', 'evolution')}"
            ),
        )

        if result["success"]:
            self.metrics.successful_modifications += 1
            improvement_record = {
                "generation": self.metrics.generation,
                "dimension": dim_name,
                "improvement": plan.get("improvement", ""),
                "impact": plan.get("impact", "unknown"),
                "enables": plan.get("enables", ""),
                "files": list(changes.keys()),
                "timestamp": datetime.now().isoformat(),
            }
            self.metrics.total_improvements.append(improvement_record)

            # Check if this improvement enables new evolution dimensions
            if plan.get("enables"):
                self._maybe_discover_dimension(plan["enables"])
        else:
            self.metrics.failed_modifications += 1

        self._save_state()
        return {
            "success": result["success"],
            "dimension": dim_name,
            "generation": self.metrics.generation,
            "improvement": plan.get("improvement", ""),
            "impact": plan.get("impact", ""),
            "enables": plan.get("enables", ""),
            "error": result.get("error", ""),
        }

    # ── Genetic Optimization ───────────────────────────────────

    def evolve_genetic(
        self,
        target_file: str,
        goal: str,
        variants: int = 3,
    ) -> dict[str, Any]:
        """
        Genetic approach: generate N variants of a file,
        test all of them, keep the best one.
        """
        current_source = self.modifier.read_source(target_file)
        if not current_source:
            return {"success": False, "error": f"File not found: {target_file}"}

        generated_variants = []
        for i in range(variants):
            prompt = (
                f"Generate variant #{i+1} of this code.\n"
                f"Goal: {goal}\n"
                f"Be creative — each variant should take a DIFFERENT approach.\n\n"
                f"## Current Code\n```python\n{current_source}\n```\n\n"
                f"Return JSON: {{\"{target_file}\": \"complete new code\"}}"
            )
            try:
                variant = self.llm.extract_json(prompt)
                code = variant.get(target_file, "")
                if code:
                    generated_variants.append(code)
                    self.metrics.genetic_variants_tested += 1
            except Exception:
                continue

        if not generated_variants:
            return {"success": False, "error": "No valid variants generated"}

        # Test each variant
        scored_variants = []
        for i, code in enumerate(generated_variants):
            valid, msg = self.modifier.validate_code(code)
            if not valid:
                continue
            sandbox = self.modifier.test_in_sandbox(code)
            if not sandbox["success"]:
                continue
            fitness = self.modifier.fitness_test(current_source, code, goal)
            score = fitness.get("confidence", 0) if fitness.get("is_better") else 0
            scored_variants.append((score, code, fitness))

        if not scored_variants:
            return {"success": False, "error": "No variants passed testing"}

        # Pick the best
        scored_variants.sort(key=lambda x: x[0], reverse=True)
        best_score, best_code, best_fitness = scored_variants[0]

        if best_score < 0.3:
            return {"success": False, "error": "No variant was clearly better"}

        # Apply the winner
        result = self.modifier.apply_modification(
            files={target_file: best_code},
            description=f"Genetic optimization [{goal}]: best of {len(generated_variants)} variants (score: {best_score:.2f})",
            force=True,  # skip fitness check — we already did it
        )
        self._save_state()
        return {
            **result,
            "variants_tested": len(generated_variants),
            "variants_passed": len(scored_variants),
            "best_score": best_score,
            "fitness": best_fitness,
        }

    # ── Autonomous Goal Generation ─────────────────────────────

    def generate_goals(self) -> list[dict[str, Any]]:
        """
        Flux sets its OWN improvement goals.
        No human needed. Flux decides what to work on.
        """
        capabilities = self.modifier.analyze_capabilities()
        deep = self.modifier.analyze_deep()

        prompt = (
            f"You are Flux, a self-evolving AGI. Analyze yourself and set goals.\n\n"
            f"## Your Current State\n"
            f"Classes: {len(capabilities['classes'])}\n"
            f"Functions: {len(capabilities['functions'])}\n"
            f"Lines of code: {capabilities['total_lines']}\n"
            f"Files: {capabilities['total_files']}\n"
            f"Imports: {len(capabilities['imports'])}\n\n"
            f"## Your Evolution History\n"
            f"Generation: {self.metrics.generation}\n"
            f"Successful modifications: {self.metrics.successful_modifications}\n"
            f"Capabilities acquired: {self.metrics.capabilities_acquired}\n\n"
            f"## Recent Improvements\n{self.metrics.total_improvements[-5:]}\n\n"
            f"## What Are You Missing?\n"
            f"Think about:\n"
            f"- What capabilities would make you dramatically more powerful?\n"
            f"- What weaknesses in your architecture should be fixed?\n"
            f"- What NEW types of things could you learn to do?\n"
            f"- How could your evolution process itself be improved?\n"
            f"- What would surprise and impress a user?\n\n"
            f"Generate 5 ambitious goals, ordered by potential impact.\n\n"
            f"Return JSON array:\n"
            f'[{{"goal": "description", "dimension": "area", '
            f'"impact": "transformative|high|medium", '
            f'"approach": "how to achieve it", '
            f'"prerequisites": ["what needs to exist first"]}}]'
        )

        try:
            goals = self.llm.extract_json(prompt)
            if isinstance(goals, list):
                self.metrics.autonomous_goals = goals
                self._save_state()
                return goals
        except Exception:
            pass
        return []

    def pursue_next_goal(self) -> dict[str, Any]:
        """Pick the highest-impact achievable goal and work toward it."""
        if not self.metrics.autonomous_goals:
            self.generate_goals()

        if not self.metrics.autonomous_goals:
            return {"success": False, "error": "No goals generated"}

        # Pick the first goal that seems achievable
        for goal in self.metrics.autonomous_goals:
            prerequisites = goal.get("prerequisites", [])
            # Check if prerequisites are met (simple heuristic)
            caps = self.modifier.analyze_capabilities()
            all_class_names = [c["name"].lower() for c in caps["classes"]]

            prereqs_met = all(
                any(p.lower() in cn for cn in all_class_names)
                for p in prerequisites
            ) if prerequisites else True

            if prereqs_met:
                # Pursue this goal
                result = self.evolve_once(dimension={
                    "name": goal.get("dimension", "autonomous"),
                    "description": goal["goal"],
                    "evaluation": goal.get("approach", ""),
                })
                return {**result, "goal": goal["goal"]}

        return {"success": False, "error": "No achievable goals found"}

    # ── Dimension Discovery ────────────────────────────────────

    def _pick_dimension(self) -> dict[str, str]:
        """Pick an evolution dimension — including self-discovered ones."""
        all_dims = SEED_DIMENSIONS + self.metrics.discovered_dimensions

        # Weighted random: favor less-explored dimensions
        dimension_counts = {}
        for imp in self.metrics.total_improvements:
            dim = imp.get("dimension", "")
            dimension_counts[dim] = dimension_counts.get(dim, 0) + 1

        # Give higher weight to less-explored dimensions
        weights = []
        for dim in all_dims:
            count = dimension_counts.get(dim["name"], 0)
            weights.append(1.0 / (count + 1))

        # Weighted random selection
        total = sum(weights)
        r = random.random() * total
        cumulative = 0
        for i, w in enumerate(weights):
            cumulative += w
            if r <= cumulative:
                return all_dims[i]
        return all_dims[0]

    def _maybe_discover_dimension(self, enables: str) -> None:
        """If an improvement enables new types of evolution, add them."""
        existing_names = {d["name"] for d in SEED_DIMENSIONS}
        existing_names |= {d["name"] for d in self.metrics.discovered_dimensions}

        prompt = (
            f"A recent improvement enables: {enables}\n\n"
            f"Does this open up a NEW area for self-improvement that "
            f"doesn't already exist in: {existing_names}?\n\n"
            f"If yes, return JSON: "
            f'[{{"name": "dim_name", "description": "what to improve", '
            f'"evaluation": "how to evaluate"}}]\n'
            f"If no new dimension, return: []"
        )

        try:
            dims = self.llm.extract_json(prompt)
            if isinstance(dims, list):
                for dim in dims:
                    if dim.get("name") and dim["name"] not in existing_names:
                        self.metrics.discovered_dimensions.append(dim)
        except Exception:
            pass

    def _summarize_sources(self, sources: dict[str, str]) -> str:
        """Smart summarization — more detail for smaller files, less for large."""
        summary = ""
        for path in sorted(sources.keys()):
            code = sources[path]
            lines = code.count("\n")
            if lines < 50:
                summary += f"\n### {path} ({lines} lines)\n```python\n{code}\n```\n"
            elif lines < 200:
                summary += f"\n### {path} ({lines} lines)\n```python\n{code[:2000]}\n```\n"
            else:
                summary += f"\n### {path} ({lines} lines)\n```python\n{code[:1000]}\n...\n```\n"
        return summary[:12000]  # stay within context

    # ── Failure-Triggered Evolution ────────────────────────────

    def evolve_on_failure(self, task: str, error: str) -> dict[str, Any]:
        """When Flux fails, it evolves. No limits on what it tries."""
        # Try capability acquisition first
        acquisition = self.acquirer.acquire(task, error)
        if acquisition["success"]:
            self.metrics.capabilities_acquired += 1
            self._save_state()
            return {
                "evolved": True,
                "method": "capability_acquisition",
                "details": acquisition,
            }

        # Try targeted self-modification
        result = self.evolve_once(dimension={
            "name": "failure_recovery",
            "description": f"Evolve to handle: {task[:300]}",
            "evaluation": f"Failed with: {error[:300]}. Fix it.",
        })

        if result["success"]:
            return {"evolved": True, "method": "self_modification", "details": result}

        # Try genetic optimization on the most relevant file
        caps = self.modifier.analyze_capabilities()
        # Find the most relevant file
        for cls in caps["classes"]:
            if any(keyword in task.lower() for keyword in cls["name"].lower().split("_")):
                genetic_result = self.evolve_genetic(
                    target_file=cls["file"],
                    goal=f"Handle this task: {task[:200]}",
                    variants=3,
                )
                if genetic_result.get("success"):
                    return {"evolved": True, "method": "genetic_optimization", "details": genetic_result}

        return {"evolved": False, "method": "exhausted", "details": {"error": "All approaches failed"}}

    # ── Background Evolution ───────────────────────────────────

    def start_background(self, interval_seconds: int = 300) -> None:
        if self._running:
            return
        self._running = True

        def _loop():
            while self._running:
                try:
                    # Alternate between directed evolution and goal pursuit
                    if self.metrics.generation % 3 == 0:
                        # Every 3rd cycle: generate and pursue autonomous goals
                        result = self.pursue_next_goal()
                    else:
                        result = self.evolve_once()

                    if result.get("success"):
                        print(
                            f"[EVOLUTION] Gen {self.metrics.generation}: "
                            f"{result.get('improvement', result.get('goal', 'evolved'))}"
                        )
                except Exception as e:
                    print(f"[EVOLUTION] Error: {e}")
                time.sleep(interval_seconds)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop_background(self) -> None:
        self._running = False

    def get_status(self) -> dict[str, Any]:
        return {
            **self.metrics.to_dict(),
            "running": self._running,
            "acquirer": self.acquirer.get_status(),
            "discovered_dimensions": self.metrics.discovered_dimensions,
            "current_goals": self.metrics.autonomous_goals[:5],
        }
