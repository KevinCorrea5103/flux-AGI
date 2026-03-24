"""Procedural Memory — stores learned skills, strategies, and action patterns.

This is the agent's muscle memory — reusable procedures that
have proven effective in past situations.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class Skill:
    """A learned procedure or strategy."""
    name: str
    description: str
    steps: list[str]
    triggers: list[str]  # situations where this skill applies
    success_rate: float = 1.0
    times_used: int = 0
    skill_id: str = ""
    created_at: datetime = field(default_factory=datetime.now)
    last_used: datetime | None = None

    def __post_init__(self):
        if not self.skill_id:
            self.skill_id = f"sk_{uuid.uuid4().hex[:12]}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "name": self.name,
            "description": self.description,
            "steps": self.steps,
            "triggers": self.triggers,
            "success_rate": self.success_rate,
            "times_used": self.times_used,
            "created_at": self.created_at.isoformat(),
            "last_used": self.last_used.isoformat() if self.last_used else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Skill:
        return cls(
            skill_id=data["skill_id"],
            name=data["name"],
            description=data["description"],
            steps=data["steps"],
            triggers=data["triggers"],
            success_rate=data.get("success_rate", 1.0),
            times_used=data.get("times_used", 0),
            created_at=datetime.fromisoformat(data["created_at"]),
            last_used=(
                datetime.fromisoformat(data["last_used"])
                if data.get("last_used")
                else None
            ),
        )


class ProceduralMemory:
    """
    Long-term procedural memory — a library of learned skills.

    Unlike episodic (what happened) and semantic (what I know),
    procedural memory is about HOW to do things — action sequences
    that have been validated through experience.
    """

    def __init__(self, persist_dir: str = "./flux_data/memory/procedural"):
        self.persist_path = Path(persist_dir)
        self.persist_path.mkdir(parents=True, exist_ok=True)
        self.skills: dict[str, Skill] = {}
        self._load()

    def _load(self) -> None:
        """Load skills from disk."""
        index_file = self.persist_path / "skills.json"
        if index_file.exists():
            data = json.loads(index_file.read_text())
            for skill_data in data:
                skill = Skill.from_dict(skill_data)
                self.skills[skill.skill_id] = skill

    def _save(self) -> None:
        """Persist skills to disk."""
        data = [s.to_dict() for s in self.skills.values()]
        index_file = self.persist_path / "skills.json"
        index_file.write_text(json.dumps(data, indent=2))

    def learn_skill(self, skill: Skill) -> str:
        """Add a new skill to the library."""
        self.skills[skill.skill_id] = skill
        self._save()
        return skill.skill_id

    def find_skill(self, situation: str) -> list[Skill]:
        """Find skills relevant to a situation based on trigger matching."""
        matches = []
        situation_lower = situation.lower()
        for skill in self.skills.values():
            score = sum(
                1 for trigger in skill.triggers
                if trigger.lower() in situation_lower
            )
            if score > 0:
                matches.append((score, skill.success_rate, skill))
        matches.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [m[2] for m in matches]

    def record_usage(self, skill_id: str, success: bool) -> None:
        """Update a skill's stats after use."""
        if skill_id not in self.skills:
            return
        skill = self.skills[skill_id]
        skill.times_used += 1
        skill.last_used = datetime.now()
        # Exponential moving average for success rate
        alpha = 0.3
        skill.success_rate = alpha * (1.0 if success else 0.0) + (1 - alpha) * skill.success_rate
        self._save()

    def get_best_skills(self, n: int = 5) -> list[Skill]:
        """Get the most reliable skills."""
        ranked = sorted(
            self.skills.values(),
            key=lambda s: (s.success_rate, s.times_used),
            reverse=True,
        )
        return ranked[:n]

    @property
    def count(self) -> int:
        return len(self.skills)
