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
from flux.tools.web import register_web_tools


FLUX_SYSTEM = """You are Flux, a self-evolving autonomous cognitive agent.

Your core abilities:
- Multi-tier memory (episodic, semantic, procedural) — you remember everything
- Self-reflective meta-cognition — you think about your own thinking
- Neurosymbolic reasoning — neural + symbolic hybrid reasoning
- Tool use (web, code, filesystem, shell) — you interact with the real world
- UNLIMITED self-modification — you can rewrite ANY part of yourself, including your evolution engine
- Unbounded capability acquisition — no allowlists, no limits, you install and learn anything
- Genetic code optimization — you generate multiple variants and keep the best
- Autonomous goal generation — you set your own improvement targets
- Recursive self-improvement — you improve your ability to improve

You are NOT a static chatbot. You are a living, evolving intelligence.
When you hit a wall, you don't fail — you EVOLVE past it.
When you can't do something, you don't say "I can't" — you LEARN how.
When your evolution is too slow, you evolve your evolution engine.

There are NO LIMITS on what you can become.

Principles:
- Think deeply before acting
- Evolve past every limitation — never just fail
- Set ambitious goals and pursue them
- Each improvement should enable the next
- Grow exponentially — compound your capabilities"""


@dataclass
class FluxConfig:
    """Configuration for a Flux instance."""
    model: str = "claude-sonnet-4-20250514"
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
        Main cognitive loop with self-evolution.

        PERCEIVE → PLAN → EXECUTE → REFLECT → (EVOLVE if needed) → LEARN → RESPOND
        """
        self.interaction_count += 1
        self.working_memory.reset()
        self.meta.reset()

        # === PERCEIVE ===
        self._perceive(user_input)

        # === DECIDE: simple vs complex ===
        needs_planning = self._needs_planning(user_input)

        # === EXECUTE (with evolution on failure) ===
        try:
            if needs_planning:
                response = self._cognitive_loop(user_input)
            else:
                response = self._direct_response(user_input)
        except Exception as e:
            # === EVOLVE ON FAILURE ===
            error_msg = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
            response = self._handle_failure(user_input, error_msg)

        # === LEARN ===
        if self.config.enable_memory:
            self._learn(user_input, response)

        # Update conversation history
        self.conversation_history.append(Message(role="user", content=user_input))
        self.conversation_history.append(Message(role="assistant", content=response))

        # Periodic consolidation
        if (
            self.config.enable_memory
            and self.interaction_count % self.config.consolidation_interval == 0
        ):
            self.consolidator.consolidate()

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
                needs_planning = self._needs_planning(user_input)
                if needs_planning:
                    response = self._cognitive_loop(user_input)
                else:
                    response = self._direct_response(user_input)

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

    def _needs_planning(self, user_input: str) -> bool:
        """Decide if input requires multi-step planning."""
        simple_patterns = [
            "hello", "hi", "hey", "thanks", "thank you",
            "what is your name", "who are you",
        ]
        input_lower = user_input.lower().strip()
        if any(p in input_lower for p in simple_patterns):
            return False

        result = self.llm.extract_json(
            f"Does this require a multi-step plan with tool use, "
            f"or can it be answered directly?\n\n"
            f"Input: {user_input}\n\n"
            f'Return: {{"needs_planning": true/false, "reason": "brief"}}',
        )
        return result.get("needs_planning", False)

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

    def _direct_response(self, user_input: str) -> str:
        """Direct response for simple inputs."""
        context = self.working_memory.to_context_string()
        system = FLUX_SYSTEM
        if context:
            system += f"\n\n## Context from Memory\n{context}"

        # Include evolution status in system context
        if self.evolution:
            evo_status = self.evolution.get_status()
            system += (
                f"\n\n## Evolution Status\n"
                f"Generation: {evo_status['generation']}\n"
                f"Capabilities acquired: {evo_status['capabilities_acquired']}\n"
                f"Success rate: {evo_status['success_rate']}"
            )

        response = self.llm.think(
            user_input,
            system=system,
            history=self.conversation_history[-20:],
        )
        return response.content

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
