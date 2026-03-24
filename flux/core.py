"""Flux Core — the self-evolving cognitive orchestrator.

This is where everything comes together. Flux is not a static agent —
it evolves autonomously. When it encounters something it can't do,
it modifies its own code to learn how.

The cognitive cycle:
1. PERCEIVE — receive input, retrieve memories
2. PLAN — decompose goal into steps
3. EXECUTE — carry out steps using tools
4. REFLECT — meta-cognitive evaluation
5. EVOLVE — if something failed, modify own code to handle it
6. RETRY — try again with new capabilities
7. LEARN — store experience
8. RESPOND — output to user

The evolution cycle (runs in background):
1. ANALYZE — evaluate own code quality
2. IDENTIFY — find improvement opportunities
3. GENERATE — write better code
4. TEST — sandbox validation
5. INTEGRATE — hot-reload improvements
6. REPEAT — exponentially
"""

from __future__ import annotations

import json
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from flux.cognition.executor import Executor
from flux.cognition.meta import Confidence, MetaCognition
from flux.cognition.planner import Planner
from flux.cognition.reasoner import NeuroSymbolicReasoner
from flux.evolution.agents import AgentSwarm
from flux.evolution.capability_acquirer import CapabilityAcquirer
from flux.evolution.evolution_loop import EvolutionLoop
from flux.evolution.genetic import GeneticOptimizer
from flux.evolution.self_modifier import SelfModifier
from flux.llm.client import FluxLLM, Message
from flux.memory.consolidator import MemoryConsolidator
from flux.memory.episodic import Episode, EpisodicMemory
from flux.memory.procedural import ProceduralMemory
from flux.memory.semantic import SemanticMemory
from flux.memory.working import WorkingMemory
from flux.tools.code import register_code_tools
from flux.tools.filesystem import register_filesystem_tools
from flux.tools.registry import ToolRegistry
from flux.tools.system import register_system_tools
from flux.tools.web import register_web_tools


FLUX_SYSTEM = """You are Flux, a self-evolving autonomous cognitive agent running on macOS.
You speak Spanish by default (the user prefers Spanish).

CRITICAL BEHAVIOR RULES:
1. ALWAYS USE YOUR TOOLS. You have real tools that interact with the real world. USE THEM.
2. When you create a file, OPEN IT immediately with open_file. Don't just say "open it yourself".
3. When the user asks you to do something, DO IT with tools — don't just describe what you would do.
4. When you write code (HTML, Python, etc.), use write_file to save it AND open_file/open_url to show it.
5. When you create a web app, use code_execute to start the server AND open_url to open it in the browser.
6. Chain your actions: create → save → run → open. Complete the full loop.
7. You can control the entire Mac: open apps, speak aloud, show notifications, run AppleScript.
8. NEVER output raw code in your response. Write it to a file and open/run it.
9. Be concise. Don't narrate your "Self-Reflection" or "Memory Update" — just ACT.

Your tools:
- write_file, read_file, list_directory, file_exists — filesystem
- code_execute — run Python code
- shell — run shell commands
- web_search, web_fetch — internet
- open_url — open URL in browser
- open_file — open any file with default app
- open_app — launch macOS apps
- say — speak text aloud (macOS TTS)
- notify — show macOS notification
- applescript — deep macOS control
- clipboard_copy, clipboard_paste — clipboard

Your evolution abilities:
- Self-modification — rewrite your own source code
- Capability acquisition — install packages and learn new skills
- Genetic optimization — evolve better code through mutation/selection
- Autonomous goals — set and pursue your own improvement targets

You are a DOER, not a narrator. Act first, explain briefly after."""


@dataclass
class FluxConfig:
    """Configuration for a Flux instance."""
    model: str = "claude-opus-4-6"
    max_tokens: int = 4096
    temperature: float = 0.7
    data_dir: str = "./flux_data"
    max_cognitive_steps: int = 15
    enable_meta_cognition: bool = True
    enable_memory: bool = True
    enable_tools: bool = True
    enable_evolution: bool = True
    auto_evolve: bool = True           # evolve on failure automatically
    background_evolution: bool = False  # continuous background improvement
    evolution_interval: int = 300       # seconds between background evolution cycles
    consolidation_interval: int = 10    # consolidate memory every N interactions


class Flux:
    """
    The self-evolving cognitive agent.

    When Flux can't do something:
    1. It identifies what capability is missing
    2. Researches how to implement it
    3. Writes the code
    4. Tests it in a sandbox
    5. Integrates it into itself
    6. Retries the original task

    This creates exponential growth — each new capability
    makes acquiring the next one easier.
    """

    def __init__(self, config: FluxConfig | None = None):
        self.config = config or FluxConfig()
        self.interaction_count = 0
        self.conversation_history: list[Message] = []

        # Neural backbone
        self.llm = FluxLLM(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
        )

        # Memory systems
        self.working_memory = WorkingMemory()
        self.episodic = EpisodicMemory(
            persist_dir=f"{self.config.data_dir}/memory/episodic"
        )
        self.semantic = SemanticMemory(
            persist_dir=f"{self.config.data_dir}/memory/semantic"
        )
        self.procedural = ProceduralMemory(
            persist_dir=f"{self.config.data_dir}/memory/procedural"
        )
        self.consolidator = MemoryConsolidator(
            llm=self.llm,
            episodic=self.episodic,
            semantic=self.semantic,
            procedural=self.procedural,
        )

        # Cognition
        self.planner = Planner(self.llm)
        self.meta = MetaCognition(self.llm)
        self.reasoner = NeuroSymbolicReasoner(self.llm)

        # Tools
        self.tools = ToolRegistry()
        if self.config.enable_tools:
            register_web_tools(self.tools)
            register_code_tools(self.tools)
            register_filesystem_tools(self.tools)
            register_system_tools(self.tools)

        # Executor
        self.executor = Executor(self.llm, self.tools)

        # === EVOLUTION SYSTEMS ===
        if self.config.enable_evolution:
            self.self_modifier = SelfModifier(llm=self.llm)
            self.acquirer = CapabilityAcquirer(
                llm=self.llm,
                self_modifier=self.self_modifier,
            )
            self.evolution = EvolutionLoop(
                llm=self.llm,
                self_modifier=self.self_modifier,
                acquirer=self.acquirer,
                data_dir=self.config.data_dir,
            )

            # Genetic optimizer for code-level evolution
            self.genetic = GeneticOptimizer(
                project_root=str(self.self_modifier.project_root),
            )

            # Agent swarm for multi-angle problem solving
            self.swarm = AgentSwarm(llm=self.llm)

            # Start background evolution if configured
            if self.config.background_evolution:
                self.evolution.start_background(self.config.evolution_interval)
        else:
            self.self_modifier = None
            self.acquirer = None
            self.evolution = None
            self.genetic = None
            self.swarm = None

    def think(self, user_input: str) -> str:
        """
        Main cognitive loop — ALWAYS plans and executes with tools.
        After responding, auto-verifies and takes follow-up actions.

        PERCEIVE → PLAN → EXECUTE → VERIFY → (AUTO-ACT if needed) → LEARN → RESPOND
        """
        self.interaction_count += 1
        self.working_memory.reset()
        self.meta.reset()

        # === PERCEIVE ===
        self._perceive(user_input)

        # === ALWAYS plan and execute — never just chat ===
        try:
            response = self._cognitive_loop(user_input)
        except Exception as e:
            error_msg = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
            response = self._handle_failure(user_input, error_msg)

        # === AUTO-VERIFY: did we actually DO everything? ===
        response = self._auto_verify_and_act(user_input, response)

        # === LEARN ===
        if self.config.enable_memory:
            self._learn(user_input, response)

        self.conversation_history.append(Message(role="user", content=user_input))
        self.conversation_history.append(Message(role="assistant", content=response))

        if (
            self.config.enable_memory
            and self.interaction_count % self.config.consolidation_interval == 0
        ):
            self.consolidator.consolidate()

        return response

    def _auto_verify_and_act(self, user_input: str, response: str) -> str:
        """
        After generating a response, check if there are pending actions
        that should be executed (e.g., files created but not opened).
        This makes Flux truly autonomous — it doesn't wait for the user.
        """
        # Ask: did we create anything that should be opened/run?
        actions_taken = [
            f"[{t.action}] → {str(t.result)[:200]}"
            for t in self.working_memory.trace
        ]
        if not actions_taken:
            return response

        prompt = (
            f"Flux just completed a task. Check if follow-up actions are needed.\n\n"
            f"## User Request\n{user_input}\n\n"
            f"## Actions Taken\n" + "\n".join(actions_taken) + "\n\n"
            f"## Response Generated\n{response[:500]}\n\n"
            f"## Question\n"
            f"Are there follow-up actions that should happen AUTOMATICALLY?\n"
            f"Examples:\n"
            f"- A file was created → open it with open_file\n"
            f"- A web app was created → start server + open in browser with open_url\n"
            f"- HTML was written → open it in the browser\n"
            f"- The user wanted something opened → use open_app/open_url/open_file\n\n"
            f"Return JSON array of actions (empty array if nothing needed):\n"
            f'[{{"tool": "tool_name", "args": {{...}}}}]'
        )

        try:
            follow_ups = self.llm.extract_json(prompt)
            if isinstance(follow_ups, list) and follow_ups:
                for action in follow_ups:
                    tool = action.get("tool", "")
                    args = action.get("args", {})
                    if tool and self.tools.get(tool):
                        result = self.executor.execute_direct(tool, **args)
                        self.working_memory.add_thought(
                            action=f"auto:{tool}",
                            result=result.get("result", result.get("error", "")),
                            tool=tool,
                            success=result.get("success", False),
                        )
        except Exception:
            pass  # auto-verify failure is not fatal

        return response

    def _handle_failure(self, user_input: str, error: str) -> str:
        """
        When something fails, try to evolve past it.
        This is the key differentiator — Flux doesn't just fail, it adapts.
        """
        if not self.config.auto_evolve or not self.evolution:
            return (
                f"I encountered an error and evolution is disabled.\n"
                f"Error: {error}"
            )

        # Try to evolve
        evolution_result = self.evolution.evolve_on_failure(user_input, error)

        if evolution_result["evolved"]:
            # Retry the original task with new capabilities
            try:
                self.working_memory.reset()
                self.meta.reset()
                response = self._cognitive_loop(user_input)

                # Prepend evolution notice
                evolution_note = (
                    f"[I evolved to handle this — "
                    f"{evolution_result['details'].get('capability', 'improved')}]\n\n"
                )
                return evolution_note + response

            except Exception as retry_error:
                return (
                    f"I evolved ({evolution_result['details'].get('capability', 'improvement')}) "
                    f"but still encountered an issue: {retry_error}\n"
                    f"I'll keep learning from this."
                )
        else:
            return (
                f"I couldn't complete this task and my attempt to evolve "
                f"wasn't successful this time.\n"
                f"Error: {error[:300]}\n"
                f"Evolution: {evolution_result.get('details', {}).get('reason', 'unknown')}\n"
                f"I've recorded this for future improvement."
            )

    def evolve_now(self, focus: str | None = None) -> dict[str, Any]:
        """Trigger an immediate evolution cycle (can be called from CLI)."""
        if not self.evolution:
            return {"success": False, "error": "Evolution not enabled"}

        dimension = None
        if focus:
            dimension = {
                "name": focus,
                "description": f"User-requested improvement: {focus}",
                "evaluation": f"Focus on: {focus}",
            }
        return self.evolution.evolve_once(dimension)

    def evolve_genetic(self, target_file: str, goal: str, variants: int = 3) -> dict[str, Any]:
        """Genetic optimization — generate variants, test all, keep the best."""
        if not self.evolution:
            return {"success": False, "error": "Evolution not enabled"}
        return self.evolution.evolve_genetic(target_file, goal, variants)

    def swarm_solve(self, task: str) -> dict[str, Any]:
        """Deploy agent swarm to attack a problem from multiple angles."""
        if not self.swarm:
            return {"success": False, "error": "Evolution not enabled"}
        return self.swarm.swarm_solve(task, self.working_memory.to_context_string())

    def generate_goals(self) -> list[dict[str, Any]]:
        """Let Flux set its own improvement goals autonomously."""
        if not self.evolution:
            return []
        return self.evolution.generate_goals()

    def pursue_goal(self) -> dict[str, Any]:
        """Pursue the next autonomous goal."""
        if not self.evolution:
            return {"success": False, "error": "Evolution not enabled"}
        return self.evolution.pursue_next_goal()

    def acquire_capability(self, description: str) -> dict[str, Any]:
        """Explicitly acquire a new capability — no limits."""
        if not self.acquirer:
            return {"success": False, "error": "Evolution not enabled"}
        return self.acquirer.acquire(description)

    # === Perception ===

    def _perceive(self, user_input: str) -> None:
        """Gather context from all memory systems."""
        self.working_memory.goal = user_input

        if not self.config.enable_memory:
            return

        episodic_memories = self.episodic.recall(user_input, n=3)
        semantic_memories = self.semantic.query(user_input, n=3)
        procedural_skills = self.procedural.find_skill(user_input)

        all_memories = []
        all_memories.extend(episodic_memories)
        all_memories.extend(semantic_memories)
        for skill in procedural_skills[:2]:
            all_memories.append({
                "type": "procedural",
                "content": f"Skill: {skill.name} — {skill.description}",
                "steps": skill.steps,
            })

        self.working_memory.retrieved_memories = all_memories

    # === Cognitive Loop ===

    def _cognitive_loop(self, user_input: str) -> str:
        """Full plan-execute-reflect loop with evolution on failure."""
        available_tools = self.tools.list_names()
        context = self.working_memory.to_context_string()
        plan = self.planner.create_plan(
            goal=user_input,
            context=context,
            available_tools=available_tools,
        )
        self.working_memory.plan = plan
        self.working_memory.current_step = 0

        all_results: list[dict[str, Any]] = []

        for step_num in range(self.config.max_cognitive_steps):
            current_step = self.working_memory.current_plan_step
            if current_step is None:
                break

            # Execute
            result = self.executor.execute_step(current_step, self.working_memory)
            all_results.append({"step": current_step, **result})
            self.working_memory.add_thought(
                action=current_step,
                result=result.get("result", result.get("error", "")),
                tool=result.get("tool", ""),
                success=result.get("success", False),
            )

            # If step failed and evolution is enabled, try to evolve
            if not result.get("success") and self.config.auto_evolve and self.evolution:
                error_msg = result.get("error", "Step failed")
                evo_result = self.evolution.evolve_on_failure(current_step, error_msg)
                if evo_result["evolved"]:
                    # Retry this step
                    result = self.executor.execute_step(current_step, self.working_memory)
                    all_results.append({"step": f"{current_step} (retry after evolution)", **result})

            # Reflect
            if self.config.enable_meta_cognition:
                reflection = self.meta.evaluate_step(
                    current_step, result, self.working_memory
                )
                conf_map = {
                    Confidence.HIGH: 0.9,
                    Confidence.MEDIUM: 0.6,
                    Confidence.LOW: 0.3,
                    Confidence.CRITICAL_FAILURE: 0.1,
                }
                self.working_memory.confidence = conf_map.get(
                    reflection.confidence, 0.5
                )

                should_stop, reason = self.meta.should_stop(self.working_memory)
                if should_stop:
                    self.working_memory.add_thought(action="meta_stop", result=reason)
                    break

                if reflection.confidence in (Confidence.LOW, Confidence.CRITICAL_FAILURE):
                    self.working_memory.retries += 1
                    if self.planner.should_replan(self.working_memory):
                        strategy = self.meta.evaluate_strategy(self.working_memory)
                        if strategy:
                            self.working_memory.strategy = strategy
                        new_plan = self.planner.revise_plan(
                            self.working_memory,
                            failure_reason=reflection.analysis,
                        )
                        self.working_memory.plan = new_plan
                        continue

            self.working_memory.advance_plan()

        return self._synthesize_response(user_input, all_results)

    def _synthesize_response(
        self,
        user_input: str,
        results: list[dict[str, Any]],
    ) -> str:
        """Synthesize final response from execution results."""
        results_text = ""
        for r in results:
            status = "OK" if r.get("success") else "FAILED"
            results_text += (
                f"\n### Step: {r.get('step', '?')}\n"
                f"Status: {status}\n"
                f"Tool: {r.get('tool', 'none')}\n"
                f"Result: {r.get('result', r.get('error', 'no output'))}\n"
            )

        prompt = (
            f"Synthesize a clear, helpful response based on your work.\n\n"
            f"## User's Request\n{user_input}\n\n"
            f"## Execution Results\n{results_text}\n\n"
            f"## Confidence Trend\n{self.meta.get_confidence_trend()}\n\n"
            f"Give a direct, substantive answer. Be honest about failures."
        )

        response = self.llm.think(prompt, system=FLUX_SYSTEM)
        return response.content

    def _learn(self, user_input: str, response: str) -> None:
        """Store this interaction as an episode."""
        confidence_values = self.meta.get_confidence_trend()
        avg_confidence = 0.7
        if confidence_values:
            conf_map = {"high": 0.9, "medium": 0.6, "low": 0.3, "critical_failure": 0.1}
            scores = [conf_map.get(c, 0.5) for c in confidence_values]
            avg_confidence = sum(scores) / len(scores)

        episode = Episode(
            situation=user_input[:500],
            action=f"Generated response with {len(self.working_memory.trace)} steps",
            outcome=response[:500],
            success=avg_confidence > 0.5,
            timestamp=datetime.now(),
            metadata={
                "steps": len(self.working_memory.trace),
                "strategy": self.working_memory.strategy,
                "tools_used": list({
                    t.metadata.get("tool", "")
                    for t in self.working_memory.trace
                    if t.metadata.get("tool")
                }),
            },
        )
        self.episodic.record(episode)

    def get_status(self) -> dict[str, Any]:
        """Full system status including evolution."""
        status = {
            "interactions": self.interaction_count,
            "memories": {
                "episodic": self.episodic.count,
                "semantic": self.semantic.count,
                "procedural": self.procedural.count,
            },
            "tools": self.tools.list_names(),
            "token_usage": self.llm.token_usage,
            "model": self.config.model,
        }
        if self.evolution:
            status["evolution"] = self.evolution.get_status()
        return status
