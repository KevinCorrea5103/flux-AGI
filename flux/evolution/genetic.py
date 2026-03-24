"""Genetic Code Evolution — AST-level mutation, crossover, and selection.

Evolves Python source code through biological-inspired mechanisms:
1. MUTATION — random changes at the AST level (always syntactically valid)
2. CROSSOVER — combine code from two parent variants
3. SELECTION — test all variants, keep the best (Darwinism)
4. NOVELTY — reward new approaches, not just better scores (prevents stagnation)

This is how Flux breeds better versions of its own code.
"""

from __future__ import annotations

import ast
import copy
import random
import subprocess
import sys
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np


@dataclass
class CodeVariant:
    """A candidate piece of code being evolved."""
    source: str
    fitness: float = 0.0
    novelty: float = 0.0
    generation: int = 0
    lineage: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def combined_score(self) -> float:
        """Fitness + novelty = drives selection away from local optima."""
        return self.fitness * 0.6 + self.novelty * 0.4


class ASTMutator(ast.NodeTransformer):
    """
    Performs random mutations on Python ASTs.
    Every mutation produces syntactically valid code.
    """

    def __init__(self, mutation_rate: float = 0.15):
        self.rate = mutation_rate

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if random.random() < self.rate:
            node.op = random.choice([
                ast.Add(), ast.Sub(), ast.Mult(), ast.FloorDiv(), ast.Mod(),
            ])
        return node

    def visit_Compare(self, node):
        self.generic_visit(node)
        if random.random() < self.rate and node.ops:
            node.ops = [random.choice([
                ast.Lt(), ast.Gt(), ast.LtE(), ast.GtE(), ast.Eq(), ast.NotEq(),
            ])]
        return node

    def visit_Constant(self, node):
        if isinstance(node.value, (int, float)) and random.random() < self.rate:
            if isinstance(node.value, int):
                node.value = node.value + random.randint(-2, 2)
            else:
                node.value = round(node.value + random.gauss(0, 0.5), 4)
        return node

    def visit_If(self, node):
        self.generic_visit(node)
        # Sometimes swap if/else branches
        if random.random() < self.rate * 0.5 and node.orelse:
            node.body, node.orelse = node.orelse, node.body
        return node

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        # Sometimes reorder statements within a function
        if random.random() < self.rate * 0.3 and len(node.body) > 2:
            # Only reorder non-return statements
            stmts = [s for s in node.body if not isinstance(s, ast.Return)]
            returns = [s for s in node.body if isinstance(s, ast.Return)]
            if len(stmts) > 1:
                random.shuffle(stmts)
                node.body = stmts + returns
        return node


class NoveltyArchive:
    """
    Rewards NOVELTY, not just fitness.
    Prevents evolution from converging on a local optimum.

    Key insight: if every variant is "better" in the same way,
    evolution stagnates. Novelty search finds genuinely new approaches.
    """

    def __init__(self, k_nearest: int = 10, threshold: float = 2.0):
        self.k = k_nearest
        self.threshold = threshold
        self.archive: list[np.ndarray] = []

    def behavior_vector(self, source: str) -> np.ndarray:
        """Convert code into a behavior vector based on structural features."""
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return np.zeros(12)

        features = np.zeros(12)
        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                features[0] += 1
            elif isinstance(node, ast.For):
                features[1] += 1
            elif isinstance(node, ast.While):
                features[2] += 1
            elif isinstance(node, ast.FunctionDef):
                features[3] += 1
            elif isinstance(node, ast.ClassDef):
                features[4] += 1
            elif isinstance(node, ast.Try):
                features[5] += 1
            elif isinstance(node, ast.Call):
                features[6] += 1
            elif isinstance(node, ast.Return):
                features[7] += 1
            elif isinstance(node, ast.Assign):
                features[8] += 1
            elif isinstance(node, ast.BinOp):
                features[9] += 1
            elif isinstance(node, ast.Compare):
                features[10] += 1
            elif isinstance(node, ast.BoolOp):
                features[11] += 1

        # Normalize
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
        return features

    def novelty_score(self, source: str) -> float:
        """How different is this code from everything in the archive?"""
        vec = self.behavior_vector(source)
        if not self.archive:
            return float("inf")

        distances = [np.linalg.norm(vec - a) for a in self.archive]
        distances.sort()
        k = min(self.k, len(distances))
        return float(np.mean(distances[:k]))

    def maybe_add(self, source: str) -> float:
        """Add to archive if novel enough. Returns novelty score."""
        score = self.novelty_score(source)
        if score > self.threshold or len(self.archive) < 10:
            self.archive.append(self.behavior_vector(source))
            # Keep archive manageable
            if len(self.archive) > 5000:
                self.archive = self.archive[-3000:]
        return score


class GeneticOptimizer:
    """
    Evolves Python source code using genetic algorithms.

    1. Create population of variants via AST mutation
    2. Test each variant in a sandbox
    3. Score by fitness + novelty
    4. Select top performers
    5. Breed next generation via crossover + mutation
    6. Repeat
    """

    def __init__(
        self,
        population_size: int = 10,
        mutation_rate: float = 0.15,
        project_root: str = ".",
    ):
        self.pop_size = population_size
        self.mutation_rate = mutation_rate
        self.mutator = ASTMutator(mutation_rate)
        self.novelty = NoveltyArchive()
        self.project_root = project_root
        self.generation = 0

    def mutate(self, source: str) -> str:
        """Create a mutated variant of source code."""
        try:
            tree = ast.parse(source)
            new_tree = self.mutator.visit(copy.deepcopy(tree))
            ast.fix_missing_locations(new_tree)
            return ast.unparse(new_tree)
        except Exception:
            return source  # return original if mutation fails

    def crossover(self, source_a: str, source_b: str) -> str:
        """Combine two source files at the line level."""
        lines_a = source_a.strip().splitlines()
        lines_b = source_b.strip().splitlines()
        min_len = min(len(lines_a), len(lines_b))
        if min_len < 2:
            return source_a
        point = random.randint(1, min_len - 1)
        result = "\n".join(lines_a[:point] + lines_b[point:])
        # Validate
        try:
            ast.parse(result)
            return result
        except SyntaxError:
            return source_a

    def evaluate_variant(self, source: str, test_code: str = "") -> float:
        """Evaluate a variant by running it in a sandbox."""
        test_script = f"{source}\n\nprint('EVAL_OK')\n"
        if test_code:
            test_script += f"\n{test_code}\n"

        try:
            result = subprocess.run(
                [sys.executable, "-c", test_script],
                capture_output=True, text=True, timeout=15,
                cwd=self.project_root,
                env={**dict(os.environ), "PYTHONPATH": self.project_root},
            )
            if result.returncode == 0 and "EVAL_OK" in result.stdout:
                # Base fitness: it works
                fitness = 0.5
                # Bonus for no stderr warnings
                if not result.stderr:
                    fitness += 0.2
                # Parsimony bonus (shorter = better, all else equal)
                line_count = len(source.strip().splitlines())
                fitness += max(0, (200 - line_count)) * 0.001
                return min(fitness, 1.0)
            return 0.0
        except (subprocess.TimeoutExpired, Exception):
            return 0.0

    def optimize(
        self,
        seed_source: str,
        goal: str,
        fitness_fn: Callable[[str], float] | None = None,
        generations: int = 5,
        test_code: str = "",
    ) -> list[CodeVariant]:
        """
        Run genetic optimization on source code.
        Returns sorted list of variants (best first).
        """
        evaluator = fitness_fn or (lambda s: self.evaluate_variant(s, test_code))

        # Create initial population through mutation
        population = [CodeVariant(source=seed_source, generation=0)]
        for _ in range(self.pop_size - 1):
            mutated = self.mutate(seed_source)
            population.append(CodeVariant(source=mutated, generation=0))

        for gen in range(generations):
            self.generation = gen

            # Evaluate all variants
            for variant in population:
                variant.fitness = evaluator(variant.source)
                variant.novelty = self.novelty.maybe_add(variant.source)
                variant.generation = gen

            # Sort by combined score
            population.sort(key=lambda v: v.combined_score, reverse=True)

            # Selection: top 40% survive
            survivors = population[:max(2, int(self.pop_size * 0.4))]

            # Breed next generation
            next_gen = list(survivors)
            while len(next_gen) < self.pop_size:
                if len(survivors) >= 2:
                    p1, p2 = random.sample(survivors, 2)
                    # Crossover
                    child_source = self.crossover(p1.source, p2.source)
                    # Mutation
                    if random.random() < self.mutation_rate:
                        child_source = self.mutate(child_source)
                else:
                    child_source = self.mutate(survivors[0].source)

                next_gen.append(CodeVariant(
                    source=child_source,
                    lineage=[str(id(p)) for p in survivors[:2]],
                ))

            population = next_gen

        # Final evaluation
        for variant in population:
            variant.fitness = evaluator(variant.source)
        population.sort(key=lambda v: v.fitness, reverse=True)
        return population
