"""Native, synchronous ask/tell particle swarm search for categorical spaces."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from math import isfinite
from numbers import Real

import numpy as np

from genio.algorithm.base import SearchAlgorithm, SearchContext
from genio.core.individual import Individual
from genio.objective.runtime import EvaluatedBatch
from genio.objective.scalarization import Scalarizer


class ParticleSwarmSearch(SearchAlgorithm):
    """Maximize GENIO scores using the classic pyswarm velocity equation.

    Positions remain continuous in inclusive ``[0, domain_length - 1]`` bounds;
    only proposals are rounded (NumPy ties-to-even) and clipped to categorical
    indexes. Singleton genes have zero position and velocity. Duplicates are
    intentional: each particle has its own identity and personal-best memory.

    Each ask proposes a generation and requires a complete tell before another
    ask. Results may arrive in any order and are correlated by individual ID.
    Failed/objective-invalid results never update personal or global bests.
    Particles without a valid personal best have no cognitive attraction; until
    any valid global best exists the swarm moves by inertia alone.

    ``max_generations`` counts the initial swarm as generation one. The optional
    evaluation budget counts proposals, including failures and duplicates, and
    can shorten the final generation. A seed reproduces genotypes, not UUIDs.
    ``minfunc`` and ``minstep`` stop on a strict global improvement after the
    initial generation, as in pyswarm; None disables either criterion. Step
    distance is measured between continuous best positions, not genotypes.

    Historical comparisons require stable scores. By default aggregate scores
    must use fixed or no normalization. With ``global_best_scalarizer``, *all*
    personal/global comparisons instead use raw maximize-oriented objectives;
    its implementation must be stable across calls, as for GeneticSearch.
    Checkpointing is deliberately unsupported.
    """

    def __init__(
        self,
        *,
        swarm_size: int = 100,
        max_generations: int = 20,
        max_evaluations: int | None = None,
        w: float = 0.5,
        c1: float = 0.5,
        c2: float = 0.5,
        minfunc: float | None = 1e-8,
        minstep: float | None = 1e-8,
        seed: int | None = None,
        global_best_scalarizer: Scalarizer | None = None,
    ) -> None:
        for name, value, minimum in (
            ("swarm_size", swarm_size, 1),
            ("max_generations", max_generations, 0),
            ("max_evaluations", max_evaluations, 0),
            ("seed", seed, 0),
        ):
            if value is None and name in ("max_evaluations", "seed"):
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        for name, value in (
            ("w", w), ("c1", c1), ("c2", c2),
            ("minfunc", minfunc), ("minstep", minstep),
        ):
            if value is None and name in ("minfunc", "minstep"):
                continue
            if (
                isinstance(value, bool) or not isinstance(value, Real)
                or not isfinite(float(value)) or value < 0
            ):
                raise ValueError(f"{name} must be a finite non-negative real number.")
        if global_best_scalarizer is not None and not isinstance(
            global_best_scalarizer, Scalarizer
        ):
            raise TypeError("global_best_scalarizer must be a Scalarizer or None.")

        self.swarm_size = swarm_size
        self.max_generations = max_generations
        self.max_evaluations = max_evaluations
        self.w, self.c1, self.c2 = float(w), float(c1), float(c2)
        self.minfunc, self.minstep = minfunc, minstep
        self.seed = seed
        self.global_best_scalarizer = global_best_scalarizer
        self._random = np.random.default_rng(seed)
        self._positions: np.ndarray | None = None
        self._velocities: np.ndarray | None = None
        self._personal_positions: np.ndarray | None = None
        self._personal_scores = np.full(swarm_size, -np.inf)
        self._global_position: np.ndarray | None = None
        self._global_score = -np.inf
        self._best: Individual | None = None
        self._pending: tuple[Individual, ...] | None = None
        self._generations = 0
        self._asked = 0
        self._converged = False

    def configure(self, context: SearchContext) -> None:
        """Require objectives and a stable scalar score for swarm memory."""
        if context.objective_schema is None or not context.has_scalarizer:
            raise ValueError("ParticleSwarmSearch requires objective schema and scalarizer.")
        if (
            context.normalization_scope in ("batch", "cumulative")
            and self.global_best_scalarizer is None
        ):
            raise ValueError(
                "Historical comparisons require fixed/no normalization or a stable "
                "global_best_scalarizer for batch/cumulative normalization."
            )
        if self.global_best_scalarizer is not None:
            self.global_best_scalarizer.validate(context.objective_schema)
        if not context.search_space.genotype_lengths or any(
            length <= 0 for length in context.search_space.genotype_lengths
        ):
            raise ValueError("ParticleSwarmSearch requires non-empty genotype domains.")
        super().configure(context)

    def ask(self) -> Sequence[Individual]:
        """Advance continuous particles and propose their discrete projections."""
        if self._pending is not None:
            raise RuntimeError("tell() is required before another ask().")
        space = self.context.search_space
        if self.should_stop():
            return ()
        upper = np.asarray(space.genotype_lengths, dtype=float) - 1.0
        shape = (self.swarm_size, len(upper))
        if self._positions is None:
            positions = self._random.random(shape) * upper
            velocities = self._random.uniform(-1.0, 1.0, shape) * upper
            self._personal_positions = positions.copy()
        else:
            assert self._velocities is not None and self._personal_positions is not None
            cognitive = self._personal_positions - self._positions
            cognitive[~np.isfinite(self._personal_scores)] = 0.0
            social = (
                self._global_position - self._positions
                if self._global_position is not None else np.zeros(shape)
            )
            with np.errstate(over="ignore", invalid="ignore"):
                velocities = (
                    self.w * self._velocities
                    + self.c1 * self._random.random(shape) * cognitive
                    + self.c2 * self._random.random(shape) * social
                )
                positions = np.clip(self._positions + velocities, 0.0, upper)
            if not np.all(np.isfinite(velocities)) or not np.all(np.isfinite(positions)):
                raise ValueError("Particle swarm dynamics produced non-finite state.")
        count = self.swarm_size
        if self.max_evaluations is not None:
            count = min(count, self.max_evaluations - self._asked)
        genotypes = np.clip(np.rint(positions[:count]), 0.0, upper).astype(int)
        proposals = tuple(
            space.from_genotype(
                tuple(int(gene) for gene in genotype),
                metadata={"algorithm": {
                    "generation": self._generations + 1,
                    "population_index": index,
                    "proposal_origin": "initialization" if not self._generations else "swarm",
                }},
            )
            for index, genotype in enumerate(genotypes)
        )
        self._positions, self._velocities = positions, velocities
        # Individuals contain mutable nested mappings; retain an authoritative snapshot.
        self._pending = deepcopy(proposals)
        self._generations += 1
        self._asked += count
        return proposals

    def tell(self, batch: EvaluatedBatch) -> None:
        """Validate the entire batch before committing any best or convergence state."""
        if self._pending is None:
            raise RuntimeError("tell() requires a pending generation from ask().")
        schema = self.context.objective_schema
        assert schema is not None
        if batch.objective_names != schema.names:
            raise ValueError("Evaluated batch objective names do not match configured objectives.")
        expected_ids = {individual.id for individual in self._pending}
        received = {item.individual.id: item for item in batch}
        if len(batch) != len(expected_ids) or received.keys() != expected_ids:
            raise ValueError("Evaluation IDs/count do not match pending proposals.")
        scores: list[float | None] = []
        for individual in self._pending:
            item = received[individual.id]
            if item.individual != individual or item.evaluation.result.individual_id != individual.id:
                raise ValueError(f"Evaluation {individual.id!r} does not match its proposal.")
            if not item.valid:
                scores.append(None)
                continue
            values = item.objective_values
            assert values is not None
            score = (
                self.global_best_scalarizer.scalarize(batch.objective_names, values.maximize)
                if self.global_best_scalarizer is not None else values.aggregate_score
            )
            if (
                isinstance(score, bool) or not isinstance(score, Real)
                or not isfinite(float(score))
            ):
                raise ValueError("Swarm score must be a finite real number.")
            scores.append(float(score))

        assert self._positions is not None and self._personal_positions is not None
        for index, (individual, score) in enumerate(zip(self._pending, scores, strict=True)):
            if score is None or score <= self._personal_scores[index]:
                continue
            self._personal_scores[index] = score
            self._personal_positions[index] = self._positions[index]
            if score <= self._global_score:
                continue
            position = self._positions[index]
            if self._global_position is not None and self._generations > 1:
                improvement = score - self._global_score
                step = np.linalg.norm(position - self._global_position)
                self._converged |= (
                    (self.minfunc is not None and improvement <= self.minfunc)
                    or (self.minstep is not None and step <= self.minstep)
                )
            self._global_score = score
            self._global_position = position.copy()
            self._best = individual
        self._pending = None

    def should_stop(self) -> bool:
        """Return whether convergence or either proposal limit was reached."""
        return (
            self._converged or self._generations >= self.max_generations
            or (self.max_evaluations is not None and self._asked >= self.max_evaluations)
        )

    def best_individuals(self) -> Sequence[Individual]:
        """Return the best valid committed proposal, or nothing before success."""
        return (deepcopy(self._best),) if self._best is not None else ()
