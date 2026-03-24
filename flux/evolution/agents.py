"""Self-Replicating Agents — Flux can spawn specialized versions of itself.

When a task is too complex for one approach, Flux spawns specialized
sub-agents that each handle a piece:
- EXPLORER agents search for solutions
- OPTIMIZER agents refine solutions
- EVALUATOR agents test and score
- MUTATOR agents create variations
- RESEARCHER agents gather information

This creates a swarm intelligence where Flux attacks problems
from multiple angles simultaneously.
"""

from __future__ import annotations

import subprocess
import sys
import json
import os
import uuid
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any

from flux.llm.client import FluxLLM


class AgentRole(Enum):
    GENERAL = auto()
    EXPLORER = auto()
    OPTIMIZER = auto()
    EVALUATOR = auto()
    MUTATOR = auto()
    RESEARCHER = auto()


@dataclass
class AgentResult:
    """Result from a spawned agent."""
    agent_id: str
    role: AgentRole
    success: bool
    output: Any
    metadata: dict[str, Any] = field(default_factory=dict)


class SpawnableAgent:
    """
    A lightweight agent that can be spawned for specific tasks.
    Runs in a subprocess for isolation.
    Each agent has a specialized role and system prompt.
    """

    ROLE_PROMPTS = {
        AgentRole.GENERAL: (
            "You are a general-purpose agent. Complete the given task thoroughly."
        ),
        AgentRole.EXPLORER: (
            "You are an EXPLORER agent. Your job is to generate multiple diverse "
            "candidate solutions. Prioritize creativity and diversity over perfection. "
            "Generate at least 3 different approaches."
        ),
        AgentRole.OPTIMIZER: (
            "You are an OPTIMIZER agent. Take the given solution and make it better. "
            "Focus on efficiency, correctness, and elegance. Be ruthless about quality."
        ),
        AgentRole.EVALUATOR: (
            "You are an EVALUATOR agent. Score and rank the given solutions. "
            "Be precise and fair. Identify strengths and weaknesses of each."
        ),
        AgentRole.MUTATOR: (
            "You are a MUTATOR agent. Create variations of the given code. "
            "Try unusual approaches. Sometimes the best solution looks nothing "
            "like the original."
        ),
        AgentRole.RESEARCHER: (
            "You are a RESEARCHER agent. Gather information about the topic. "
            "Be thorough and cite your sources. Synthesize findings into "
            "actionable insights."
        ),
    }

    def __init__(self, llm: FluxLLM, role: AgentRole = AgentRole.GENERAL):
        self.id = str(uuid.uuid4())[:8]
        self.llm = llm
        self.role = role
        self.system_prompt = self.ROLE_PROMPTS[role]

    def run(self, task: str, context: str = "") -> AgentResult:
        """Execute a task with this agent's specialized perspective."""
        prompt = f"## Task\n{task}\n"
        if context:
            prompt += f"\n## Context\n{context}\n"

        prompt += (
            f"\nRespond with JSON:\n"
            f'{{"result": "your output", "confidence": 0.0-1.0, '
            f'"reasoning": "brief explanation"}}'
        )

        try:
            response = self.llm.extract_json(prompt, system=self.system_prompt)
            return AgentResult(
                agent_id=self.id,
                role=self.role,
                success=True,
                output=response.get("result", response),
                metadata={
                    "confidence": response.get("confidence", 0.5),
                    "reasoning": response.get("reasoning", ""),
                },
            )
        except Exception as e:
            return AgentResult(
                agent_id=self.id,
                role=self.role,
                success=False,
                output=str(e),
            )


class AgentSwarm:
    """
    Spawn multiple specialized agents to attack a problem from all angles.

    The swarm pattern:
    1. EXPLORE — generate diverse candidate solutions
    2. EVALUATE — score and rank all candidates
    3. OPTIMIZE — improve the best candidates
    4. MUTATE — create variations to escape local optima
    5. EVALUATE again — pick the winner
    """

    def __init__(self, llm: FluxLLM):
        self.llm = llm
        self.agents: list[SpawnableAgent] = []
        self.results: list[AgentResult] = []

    def spawn(self, role: AgentRole) -> SpawnableAgent:
        agent = SpawnableAgent(self.llm, role)
        self.agents.append(agent)
        return agent

    def swarm_solve(self, task: str, context: str = "") -> dict[str, Any]:
        """
        Full swarm attack on a problem.
        Returns the best solution found by any agent.
        """
        all_results = []

        # Phase 1: Explore — 3 explorers generate diverse solutions
        explorer_results = []
        for _ in range(3):
            explorer = self.spawn(AgentRole.EXPLORER)
            result = explorer.run(task, context)
            explorer_results.append(result)
            all_results.append(result)

        # Collect all candidate solutions
        candidates = [
            r.output for r in explorer_results if r.success
        ]
        if not candidates:
            return {"success": False, "error": "No candidates generated"}

        # Phase 2: Evaluate
        evaluator = self.spawn(AgentRole.EVALUATOR)
        eval_context = f"Candidates to evaluate:\n{json.dumps(candidates, default=str)}"
        eval_result = evaluator.run(
            f"Rank these solutions for: {task}",
            eval_context,
        )
        all_results.append(eval_result)

        # Phase 3: Optimize the best candidate
        best_candidate = candidates[0]  # simplified — use eval rankings in production
        if eval_result.success and isinstance(eval_result.output, str):
            best_candidate = eval_result.output

        optimizer = self.spawn(AgentRole.OPTIMIZER)
        opt_result = optimizer.run(
            f"Optimize this solution for: {task}",
            f"Solution to optimize:\n{best_candidate}",
        )
        all_results.append(opt_result)

        # Phase 4: Mutate for novelty
        mutator = self.spawn(AgentRole.MUTATOR)
        mut_result = mutator.run(
            f"Create a creative variation for: {task}",
            f"Original solution:\n{best_candidate}",
        )
        all_results.append(mut_result)

        # Phase 5: Final evaluation
        final_candidates = [
            r.output for r in all_results
            if r.success and r.role in (AgentRole.OPTIMIZER, AgentRole.MUTATOR)
        ]
        if final_candidates:
            final_eval = self.spawn(AgentRole.EVALUATOR)
            final_result = final_eval.run(
                f"Pick the BEST solution for: {task}",
                f"Final candidates:\n{json.dumps(final_candidates, default=str)}",
            )
            all_results.append(final_result)

        self.results = all_results

        # Return the best result
        successful = [r for r in all_results if r.success]
        if not successful:
            return {"success": False, "error": "Swarm failed to produce any results"}

        # Pick highest confidence
        best = max(
            successful,
            key=lambda r: r.metadata.get("confidence", 0),
        )
        return {
            "success": True,
            "result": best.output,
            "confidence": best.metadata.get("confidence", 0),
            "agents_spawned": len(self.agents),
            "agents_succeeded": len(successful),
            "method": best.role.name,
        }

    def get_status(self) -> dict[str, Any]:
        return {
            "agents_spawned": len(self.agents),
            "results": len(self.results),
            "roles": [a.role.name for a in self.agents],
        }
