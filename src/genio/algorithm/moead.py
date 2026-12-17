"""Categorical MOEA/D with external GENIO evaluation and pymoo ask/tell."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from numbers import Real

import numpy as np
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.core.individual import Individual as PymooIndividual
from pymoo.core.population import Population
from pymoo.core.problem import Problem
from pymoo.core.sampling import Sampling
from pymoo.core.termination import NoTermination
from pymoo.operators.crossover.ux import UniformCrossover
from pymoo.problems.static import StaticProblem
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.util.ref_dirs import get_reference_directions

from genio.algorithm.base import SearchAlgorithm, SearchContext
from genio.algorithm.nsga2 import (
    NSGA2Search,
    _CategoricalMutation,
    _GenotypeSampling,
)
from genio.core.evaluation import Evaluation
from genio.core.individual import Individual
from genio.objective.base import ObjectiveSchema
from genio.objective.runtime import EvaluatedBatch


class _FailureAwareMOEAD(MOEAD):
    """Keep infinite failure penalties out of decomposition arithmetic.

    The upstream loop still performs mating, ideal updates and replacement.
    A valid offspring always replaces failed neighbours, even if initialization
    failed entirely. Invalid offspring cannot replace anything. Thus an infinite
    initial ideal becomes finite as soon as the first valid offspring arrives.
    """

    def _replace(self, k, off):
        if not off.get("genio_valid"):
            return
        neighbors = self.neighbors[k]
        valid = np.asarray(self.pop[neighbors].get("genio_valid"), dtype=bool)
        replace = ~valid
        if np.any(valid):
            valid_neighbors = neighbors[valid]
            weights = self.ref_dirs[valid_neighbors]
            current = self.decomposition.do(
                self.pop[valid_neighbors].get("F"),
                weights=weights,
                ideal_point=self.ideal,
            )
            proposed = self.decomposition.do(
                off.F[None, :],
                weights=weights,
                ideal_point=self.ideal,
            )
            replace[valid] = proposed < current
        self.pop[neighbors[replace]] = off


class MOEADSearch(SearchAlgorithm):
    """Search categorical genotypes using pymoo's sequential MOEA/D.

    ``population_size`` reference directions define the number of subproblems.
    Unless supplied explicitly, energy reference directions are generated with
    the configured seed. ``n_neighbors`` is capped at the population size.
    Duplicate genotypes are permitted, as required by MOEA/D replacement.

    One generation is the initial population or a sweep of ``population_size``
    sequential offspring. Consequently ``max_generations=G`` evaluates exactly
    ``G * population_size`` candidates, in ``1 + (G-1)*population_size`` batches
    for G > 0. No extra proposal is requested past this budget. Each ask requires
    a complete matching tell; rejected input can be corrected and retried.

    Objective orientations come exclusively from EvaluatedBatch's minimization
    matrix, not raw metrics, normalized values or scalar scores. Failed and
    invalid-objective evaluations receive +inf and never enter best_individuals.
    The returned best set is the nondominated valid current population, deduped
    by search index, including updates during a partially completed sweep.

    Seed reproducibility covers genotype proposals given identical ordered
    evaluations, configuration, search space and pymoo/NumPy versions. Evaluation
    execution itself is outside this guarantee. Checkpointing is unsupported:
    pymoo keeps a live generator between sequential ask/tell calls.
    """

    def __init__(
        self,
        *,
        population_size: int = 80,
        max_generations: int = 20,
        n_neighbors: int = 15,
        prob_neighbor_mating: float = 0.7,
        reference_directions: Sequence[Sequence[float]] | None = None,
        crossover_probability: float = 0.9,
        mutation_probability: float | None = None,
        balanced_initialization: bool = True,
        initial_population: Sequence[Sequence[int]] | None = None,
        seed: int = 0,
    ) -> None:
        #TODO: SI HAY COMPROBACIONES COMUNES MOVERLAS A OTRA CLASE INTERMEDIA
        NSGA2Search._validate_configuration(
            population_size=population_size,
            max_generations=max_generations,
            crossover_probability=crossover_probability,
            mutation_probability=mutation_probability,
            eliminate_duplicates=False,
            balanced_initialization=balanced_initialization,
            seed=seed,
        )
        if population_size < 2:
            raise ValueError("population_size must be at least two for mating.")
        if (
            isinstance(n_neighbors, bool)
            or not isinstance(n_neighbors, int)
            or n_neighbors < 2
        ):
            raise ValueError("n_neighbors must be an integer of at least two.")
        if (
            isinstance(prob_neighbor_mating, bool)
            or not isinstance(prob_neighbor_mating, Real)
            or not 0 <= prob_neighbor_mating <= 1
        ):
            raise ValueError("prob_neighbor_mating must be between 0 and 1.")
        self.population_size = population_size
        self.max_generations = max_generations
        self.n_neighbors = n_neighbors
        self.prob_neighbor_mating = float(prob_neighbor_mating)
        self.crossover_probability = float(crossover_probability)
        self.mutation_probability = mutation_probability
        self.balanced_initialization = balanced_initialization
        self.seed = seed
        self.initial_population = NSGA2Search._normalize_initial_population(
            initial_population
        )
        if (
            self.initial_population is not None
            and len(self.initial_population) != population_size
        ):
            raise ValueError(
                "initial_population must contain exactly population_size genotypes."
            )
        self.reference_directions: tuple[tuple[float, ...], ...] | None = None
        if reference_directions is not None:
            directions = np.asarray(reference_directions, dtype=float)
            if (
                directions.ndim != 2
                or directions.shape[0] != population_size
                or directions.shape[1] < 2
                or not np.all(np.isfinite(directions))
                or np.any(directions < 0)
                or not np.allclose(directions.sum(axis=1), 1.0)
                or len(np.unique(directions, axis=0)) != population_size
            ):
                raise ValueError(
                    "reference_directions must be distinct finite simplex rows "
                    "matching population_size."
                )
            self.reference_directions = tuple(
                tuple(float(x) for x in row) for row in directions
            )
        self._objective_schema: ObjectiveSchema | None = None
        self._algorithm: _FailureAwareMOEAD | None = None
        self._problem: Problem | None = None
        self._pending: PymooIndividual | Population | None = None
        self._pending_population: Population | None = None
        self._pending_individuals: tuple[Individual, ...] | None = None
        self._evaluation_by_id: dict[str, Evaluation] = {}
        self._completed_generations = 0
        self._offspring_in_generation = 0
        self._exhausted = False

    def configure(self, context: SearchContext) -> None:
        """Bind one context with at least two objectives."""
        if not isinstance(context, SearchContext):
            raise TypeError("context must be a SearchContext.")
        schema = context.objective_schema
        if schema is None or len(schema) < 2:
            raise ValueError("MOEADSearch requires at least two objectives.")
        if self.reference_directions is None and self.population_size < len(schema):
            raise ValueError(
                "population_size must cover all objectives for generated "
                "reference directions."
            )
        if (
            self.reference_directions is not None
            and len(self.reference_directions[0]) != len(schema)
        ):
            raise ValueError(
                "reference_directions columns must match the objective schema."
            )
        super().configure(context)
        self._objective_schema = schema

    def _initialize_pymoo(self) -> None:
        space = self.context.search_space
        if not space.genotype_lengths or any(
            length <= 0 for length in space.genotype_lengths
        ):
            raise ValueError("MOEADSearch requires non-empty genotype domains.")
        sampling: Sampling | np.ndarray
        if self.initial_population is not None:
            for genotype in self.initial_population:
                space.genotype_to_index(genotype)
            sampling = np.asarray(self.initial_population, dtype=int)
        else:
            sampling = _GenotypeSampling(
                space, balanced=self.balanced_initialization, unique=False
            )
        assert self._objective_schema is not None
        directions = (
            np.asarray(self.reference_directions, dtype=float)
            if self.reference_directions is not None
            else get_reference_directions(
                "energy", len(self._objective_schema), self.population_size, seed=self.seed
            )
        )
        problem = Problem(
            n_var=len(space.genotype_lengths),
            n_obj=len(self._objective_schema),
            xl=np.zeros(len(space.genotype_lengths), dtype=int),
            xu=np.asarray(space.genotype_lengths, dtype=int) - 1,
            vtype=int,
        )
        algorithm = _FailureAwareMOEAD(
            ref_dirs=directions,
            n_neighbors=min(self.n_neighbors, self.population_size),
            prob_neighbor_mating=self.prob_neighbor_mating,
            sampling=sampling,
            crossover=UniformCrossover(prob=self.crossover_probability),
            mutation=_CategoricalMutation(prob=1.0, prob_var=self.mutation_probability),
        )
        algorithm.setup(
            problem, termination=NoTermination(), seed=self.seed, verbose=False
        )
        self._problem = problem
        self._algorithm = algorithm

    def ask(self) -> Sequence[Individual]:
        """Return initialization or a single sequential offspring in proposal order."""
        if self._pending_population is not None:
            raise RuntimeError("tell() is required before another ask().")
        if self.should_stop():
            return ()
        if self._algorithm is None:
            self._initialize_pymoo()
        assert self._algorithm is not None
        proposal = self._algorithm.ask()
        if proposal is None:
            self._exhausted = True
            return ()
        population = (
            Population.create(proposal)
            if isinstance(proposal, PymooIndividual)
            else proposal
        )
        if len(population) == 0:
            self._exhausted = True
            return ()
        initial = self._completed_generations == 0
        space = self.context.search_space
        genotypes = NSGA2Search._population_genotypes(
            population,
            space,
            expected_size=self.population_size if initial else 1,
        )
        individuals = tuple(
            space.from_genotype(
                genotype,
                metadata={
                    "algorithm": {
                        "name": "moead",
                        "generation": self._completed_generations + 1,
                        "population_index": (
                            index if initial else self._offspring_in_generation
                        ),
                        "proposal_origin": (
                            "initialization" if initial else "offspring"
                        ),
                    }
                },
            )
            for index, genotype in enumerate(genotypes)
        )
        population.set("genio_id", [individual.id for individual in individuals])
        self._pending = proposal
        self._pending_population = population
        self._pending_individuals = deepcopy(individuals)
        return individuals

    def tell(self, batch: EvaluatedBatch) -> None:
        """Validate the entire batch before feeding the original pymoo proposal."""
        if self._pending_population is None or self._pending_individuals is None:
            raise RuntimeError("tell() requires a pending proposal from ask().")
        if not isinstance(batch, EvaluatedBatch):
            raise TypeError("batch must be an EvaluatedBatch.")
        ordered = NSGA2Search._validate_and_order_evaluations(
            batch.evaluations, self._pending_individuals
        )
        assert self._objective_schema is not None
        if batch.objective_names != self._objective_schema.names:
            raise ValueError(
                "EvaluatedBatch objective names do not match the configured schema."
            )
        matrix = batch.minimization_matrix_with_placeholder(invalid_value=0.0)
        by_id = {
            item.individual.id: (row, item.valid)
            for item, row in zip(batch.items, matrix, strict=True)
        }
        rows, valid = zip(
            *(by_id[evaluation.individual.id] for evaluation in ordered), strict=True
        )
        values = np.asarray(rows, dtype=float)
        expected = (len(ordered), len(self._objective_schema))
        if values.shape != expected or not np.all(np.isfinite(values)):
            raise ValueError(
                "EvaluatedBatch must supply a finite objective matrix matching the schema."
            )
        validity = np.asarray(valid, dtype=bool)
        values[~validity] = np.inf
        population = self._pending_population
        assert self._algorithm is not None and self._problem is not None
        population.set("genio_valid", validity)
        self._algorithm.evaluator.eval(StaticProblem(self._problem, F=values), population)
        # LoopwiseAlgorithm's suspended generator expects Individual, not Population.
        self._algorithm.tell(infills=self._pending)
        self._evaluation_by_id.update(
            (evaluation.individual.id, deepcopy(evaluation)) for evaluation in ordered
        )
        if self._completed_generations == 0:
            self._completed_generations = 1
        else:
            self._offspring_in_generation += 1
            if self._offspring_in_generation == self.population_size:
                self._completed_generations += 1
                self._offspring_in_generation = 0
        self._pending = None
        self._pending_population = None
        self._pending_individuals = None

    def should_stop(self) -> bool:
        """Stop after the configured number of complete population sweeps."""
        return self._exhausted or self._completed_generations >= self.max_generations

    def best_individuals(self) -> Sequence[Individual]:
        """Return nondominated valid current members, never stale pymoo opt state."""
        if self._algorithm is None or self._algorithm.pop is None:
            return ()
        population = self._algorithm.pop
        valid = np.asarray(population.get("genio_valid"), dtype=bool)
        population = population[valid]
        if len(population) == 0:
            return ()
        front = NonDominatedSorting().do(
            population.get("F"), only_non_dominated_front=True
        )
        best: list[Individual] = []
        seen: set[int | str] = set()
        for member in population[front]:
            evaluation = self._evaluation_by_id.get(str(member.get("genio_id")))
            if evaluation is None:
                continue
            individual = evaluation.individual
            key = (
                individual.search_index
                if individual.search_index is not None
                else individual.id
            )
            if key in seen:
                continue
            seen.add(key)
            best.append(deepcopy(individual))
        return tuple(best)


__all__ = ["MOEADSearch"]
