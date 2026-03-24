"""Memory Consolidator — distills episodic experiences into semantic knowledge and procedural skills.

This is analogous to how sleep consolidates memories in biological brains:
patterns across episodes become facts, and repeated action sequences become skills.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from flux.llm.client import FluxLLM
from flux.memory.episodic import EpisodicMemory
from flux.memory.procedural import ProceduralMemory, Skill
from flux.memory.semantic import KnowledgeNode, SemanticMemory


class MemoryConsolidator:
    """
    Runs periodic consolidation — the agent's 'sleep cycle'.

    1. Reviews recent episodes
    2. Extracts patterns → semantic knowledge
    3. Identifies repeated successful strategies → procedural skills
    """

    def __init__(
        self,
        llm: FluxLLM,
        episodic: EpisodicMemory,
        semantic: SemanticMemory,
        procedural: ProceduralMemory,
    ):
        self.llm = llm
        self.episodic = episodic
        self.semantic = semantic
        self.procedural = procedural

    def consolidate(self, n_recent: int = 20) -> dict[str, Any]:
        """Run a full consolidation cycle."""
        episodes = self.episodic.get_recent(n_recent)
        if len(episodes) < 3:
            return {"status": "skipped", "reason": "not enough episodes"}

        results = {
            "knowledge_extracted": 0,
            "skills_learned": 0,
        }

        # Phase 1: Extract semantic knowledge from episode patterns
        knowledge = self._extract_knowledge(episodes)
        for node in knowledge:
            self.semantic.learn(node)
            results["knowledge_extracted"] += 1

        # Phase 2: Identify procedural skills from successful action patterns
        skills = self._extract_skills(episodes)
        for skill in skills:
            self.procedural.learn_skill(skill)
            results["skills_learned"] += 1

        results["status"] = "completed"
        return results

    def _extract_knowledge(self, episodes: list[dict]) -> list[KnowledgeNode]:
        """Use LLM to find patterns across episodes and create knowledge nodes."""
        episode_text = "\n---\n".join(
            ep.get("content", "") for ep in episodes
        )
        prompt = (
            "Analyze these experiences and extract general knowledge — facts, "
            "patterns, or principles that would be useful to remember.\n\n"
            f"## Experiences\n{episode_text}\n\n"
            "Return a JSON array of knowledge items, each with:\n"
            '- "content": the knowledge statement\n'
            '- "keywords": array of relevant keywords\n'
            '- "confidence": 0.0 to 1.0 how confident you are\n'
            "\nOnly extract genuinely useful, non-obvious insights."
        )

        try:
            items = self.llm.extract_json(prompt)
            if not isinstance(items, list):
                return []
        except Exception:
            return []

        nodes = []
        for item in items:
            if not isinstance(item, dict) or "content" not in item:
                continue
            nodes.append(KnowledgeNode(
                content=item["content"],
                keywords=item.get("keywords", []),
                source="consolidation",
                confidence=float(item.get("confidence", 0.7)),
            ))
        return nodes

    def _extract_skills(self, episodes: list[dict]) -> list[Skill]:
        """Identify repeated successful action patterns and create skills."""
        successful = [ep for ep in episodes if ep.get("success") == "True"]
        if len(successful) < 2:
            return []

        episode_text = "\n---\n".join(
            ep.get("content", "") for ep in successful
        )
        prompt = (
            "Analyze these successful experiences and identify reusable strategies "
            "or procedures — action patterns that worked well and could be applied again.\n\n"
            f"## Successful Experiences\n{episode_text}\n\n"
            "Return a JSON array of skills, each with:\n"
            '- "name": short skill name\n'
            '- "description": what this skill does\n'
            '- "steps": array of action steps\n'
            '- "triggers": array of situation keywords where this skill applies\n'
            "\nOnly extract genuinely reusable patterns."
        )

        try:
            items = self.llm.extract_json(prompt)
            if not isinstance(items, list):
                return []
        except Exception:
            return []

        skills = []
        for item in items:
            if not isinstance(item, dict) or "name" not in item:
                continue
            skills.append(Skill(
                name=item["name"],
                description=item.get("description", ""),
                steps=item.get("steps", []),
                triggers=item.get("triggers", []),
            ))
        return skills
