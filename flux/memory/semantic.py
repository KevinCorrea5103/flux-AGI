"""Semantic Memory — stores facts, knowledge, and learned concepts.

This is the agent's knowledge base — distilled understanding
that emerges from experience and explicit learning.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import chromadb


@dataclass
class KnowledgeNode:
    """A piece of knowledge with connections to related concepts."""
    content: str
    keywords: list[str]
    source: str  # where this knowledge came from
    confidence: float = 1.0
    connections: list[str] = field(default_factory=list)  # IDs of related nodes
    node_id: str = ""
    created_at: datetime = field(default_factory=datetime.now)
    access_count: int = 0

    def __post_init__(self):
        if not self.node_id:
            self.node_id = f"kn_{uuid.uuid4().hex[:12]}"


class SemanticMemory:
    """
    Long-term semantic memory — a knowledge graph stored as vectors.

    Stores facts, concepts, and their relationships. Grows through:
    1. Direct learning (user teaches something)
    2. Consolidation (patterns extracted from episodic memory)
    3. Inference (new connections discovered between existing knowledge)
    """

    def __init__(self, persist_dir: str = "./flux_data/memory/semantic"):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name="semantic_memory",
            metadata={"hnsw:space": "cosine"},
        )

    def learn(self, node: KnowledgeNode) -> str:
        """Store a new piece of knowledge."""
        self.collection.add(
            ids=[node.node_id],
            documents=[node.content],
            metadatas=[{
                "keywords": ",".join(node.keywords),
                "source": node.source,
                "confidence": str(node.confidence),
                "connections": ",".join(node.connections),
                "created_at": node.created_at.isoformat(),
                "access_count": str(node.access_count),
            }],
        )
        return node.node_id

    def query(
        self,
        question: str,
        n: int = 5,
        min_confidence: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant knowledge."""
        count = self.collection.count()
        if count == 0:
            return []

        results = self.collection.query(
            query_texts=[question],
            n_results=min(n, count),
        )
        knowledge = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                meta = results["metadatas"][0][i] if results["metadatas"] else {}
                conf = float(meta.get("confidence", "1.0"))
                if conf < min_confidence:
                    continue
                distance = results["distances"][0][i] if results["distances"] else 0
                knowledge.append({
                    "id": results["ids"][0][i],
                    "content": doc,
                    "type": "semantic",
                    "relevance": 1 - distance,
                    "confidence": conf,
                    "keywords": meta.get("keywords", "").split(","),
                    "source": meta.get("source", ""),
                })
        return knowledge

    def update_knowledge(self, node_id: str, new_content: str, new_confidence: float) -> None:
        """Update existing knowledge with new information."""
        existing = self.collection.get(ids=[node_id], include=["metadatas"])
        if not existing["ids"]:
            return
        meta = existing["metadatas"][0]
        meta["confidence"] = str(new_confidence)
        meta["access_count"] = str(int(meta.get("access_count", "0")) + 1)
        self.collection.update(
            ids=[node_id],
            documents=[new_content],
            metadatas=[meta],
        )

    def find_connections(self, node_id: str) -> list[dict[str, Any]]:
        """Find knowledge connected to a given node."""
        existing = self.collection.get(ids=[node_id], include=["documents", "metadatas"])
        if not existing["ids"]:
            return []
        doc = existing["documents"][0]
        # Use the document itself to find semantically related knowledge
        return self.query(doc, n=6)[1:]  # exclude self

    @property
    def count(self) -> int:
        return self.collection.count()
