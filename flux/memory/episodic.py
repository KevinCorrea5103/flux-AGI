"""Episodic Memory — stores experiences as (situation, action, outcome) traces.

Uses ChromaDB for vector-based retrieval of past experiences.
Over time, episodic memories get consolidated into semantic knowledge.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import chromadb


@dataclass
class Episode:
    """A single experience record."""
    situation: str
    action: str
    outcome: str
    success: bool
    timestamp: datetime
    metadata: dict[str, Any]
    episode_id: str = ""

    def __post_init__(self):
        if not self.episode_id:
            self.episode_id = f"ep_{uuid.uuid4().hex[:12]}"

    @property
    def narrative(self) -> str:
        """Natural language representation for embedding."""
        status = "succeeded" if self.success else "failed"
        return (
            f"Situation: {self.situation}\n"
            f"Action taken: {self.action}\n"
            f"Outcome ({status}): {self.outcome}"
        )


class EpisodicMemory:
    """
    Long-term episodic memory — records and retrieves experiences.

    Think of this as the agent's autobiography: what happened,
    what it did, and how it turned out.
    """

    def __init__(self, persist_dir: str = "./flux_data/memory/episodic"):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name="episodic_memory",
            metadata={"hnsw:space": "cosine"},
        )

    def record(self, episode: Episode) -> str:
        """Store a new experience."""
        self.collection.add(
            ids=[episode.episode_id],
            documents=[episode.narrative],
            metadatas=[{
                "situation": episode.situation[:500],
                "action": episode.action[:500],
                "outcome": episode.outcome[:500],
                "success": str(episode.success),
                "timestamp": episode.timestamp.isoformat(),
                **{k: str(v)[:200] for k, v in episode.metadata.items()},
            }],
        )
        return episode.episode_id

    def recall(
        self,
        query: str,
        n: int = 5,
        success_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant past experiences."""
        where = {"success": "True"} if success_only else None
        results = self.collection.query(
            query_texts=[query],
            n_results=min(n, self.collection.count() or 1),
            where=where,
        )
        episodes = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                meta = results["metadatas"][0][i] if results["metadatas"] else {}
                distance = results["distances"][0][i] if results["distances"] else 0
                episodes.append({
                    "id": results["ids"][0][i],
                    "content": doc,
                    "type": "episodic",
                    "relevance": 1 - distance,  # cosine similarity
                    **meta,
                })
        return episodes

    def get_recent(self, n: int = 10) -> list[dict[str, Any]]:
        """Get the most recent episodes."""
        all_data = self.collection.get(
            include=["documents", "metadatas"],
        )
        if not all_data["ids"]:
            return []
        # Sort by timestamp descending
        paired = list(zip(
            all_data["ids"],
            all_data["documents"],
            all_data["metadatas"],
        ))
        paired.sort(
            key=lambda x: x[2].get("timestamp", ""),
            reverse=True,
        )
        return [
            {"id": p[0], "content": p[1], "type": "episodic", **p[2]}
            for p in paired[:n]
        ]

    @property
    def count(self) -> int:
        return self.collection.count()
