"""Synthetic session integration and strict particle-swarm protocol tests."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from genio.algorithm.base import SearchContext
from genio.algorithm.pyswarm import ParticleSwarmSearch
from genio.checkpoint.errors import CheckpointNotSupportedError
from genio.core.evaluation import Evaluation
from genio.core.result import Result
from genio.evaluation.step import EvaluationStep
from genio.evaluation.task import EvaluationOutput, EvaluationTask
from genio.evaluation.workflow import EvaluationWorkflow
from genio.objective.base import MetricObjective, ObjectiveSet
from genio.objective.runtime import (
    EvaluatedBatch, EvaluatedIndividual, ObjectiveEvaluationStatus, ObjectiveValues,
)
from genio.objective.scalarization import IdentityScalarizer, Scalarizer
from genio.search_space.space import SearchSpace
from genio.search_space.spec import DesignDimensionSpec, SearchScenarioSpec
from genio.session.optimization import OptimizationSession


class QuadraticTask(EvaluationTask):
    def run(self, context):
        x = self.individual.values["design"]["x"]
        return EvaluationOutput(metrics={"cost": float((x - 3) ** 2)})


def space(length=7):
    return SearchSpace.from_scenario(SearchScenarioSpec(
        id="swarm-tests", slots=(), design_spaces={"design": {
            "x": DesignDimensionSpec(tuple(range(length))),
            "singleton": DesignDimensionSpec(("fixed",)),
        }},
    ))


def objectives(direction="maximize"):
    return ObjectiveSet(
        (MetricObjective("synthetic.cost", direction, name="score"),),
        scalarizer=IdentityScalarizer(),
    )


def configured(**kwargs):
    algorithm = ParticleSwarmSearch(minfunc=None, minstep=None, **kwargs)
    algorithm.configure(SearchContext(space(), objectives().schema, has_scalarizer=True))
    return algorithm


def batch(proposals, scores, *, aggregates=None):
    items = []
    for index, (individual, score) in enumerate(zip(proposals, scores, strict=True)):
        if score == "failed":
            evaluation = Evaluation(individual, Result.failed(individual.id, "synthetic failure"))
            item = EvaluatedIndividual(
                evaluation, None, ObjectiveEvaluationStatus.EVALUATION_FAILED,
            )
        elif score == "invalid":
            evaluation = Evaluation(individual, Result.success(individual.id))
            item = EvaluatedIndividual(
                evaluation, None, ObjectiveEvaluationStatus.INVALID_OBJECTIVES, "missing metric",
            )
        else:
            evaluation = Evaluation(individual, Result.success(individual.id))
            values = ObjectiveValues(
                ("score",), (score,), (-score,), (score,),
                aggregate_score=aggregates[index] if aggregates is not None else score,
            )
            item = EvaluatedIndividual(evaluation, values, ObjectiveEvaluationStatus.VALID)
        items.append(item)
    return EvaluatedBatch(tuple(items), ("score",))


@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_real_session_with_synthetic_tasks(tmp_path, direction):
    algorithm = ParticleSwarmSearch(
        swarm_size=3, max_generations=3, max_evaluations=5,
        seed=7, minfunc=None, minstep=None,
    )
    result = OptimizationSession(
        space(), algorithm,
        EvaluationWorkflow((EvaluationStep("synthetic", QuadraticTask),)),
        objective_set=objectives(direction), work_dir=tmp_path, show_progress=False,
    ).run()
    assert len(result.evaluations) == 5
    assert len(result.best_individuals) == 1
    best = result.best_individuals[0]
    scored = {e.individual.id: e.result.metrics["synthetic.cost"] for e in result.evaluations}
    assert scored[best.id] == (max if direction == "maximize" else min)(scored.values())
    assert [e.individual.metadata["algorithm"]["generation"] for e in result.evaluations] == [1, 1, 1, 2, 2]
    assert algorithm.should_stop()
    assert algorithm.ask() == ()


def test_exact_pyswarm_equation_and_continuous_memory():
    algorithm = configured(swarm_size=3, seed=10, w=0.6, c1=0.7, c2=0.8)
    rng = np.random.default_rng(10)
    upper = np.array([6.0, 0.0])
    positions = rng.random((3, 2)) * upper
    velocities = rng.uniform(-1.0, 1.0, (3, 2)) * upper
    first = algorithm.ask()
    np.testing.assert_array_equal(algorithm._positions, positions)
    np.testing.assert_array_equal(algorithm._velocities, velocities)
    algorithm.tell(batch(first, [-4.0, -1.0, -3.0]))
    assert algorithm.best_individuals()[0] == first[1]
    personal = positions.copy()
    global_position = positions[1].copy()
    for _ in range(2):
        velocities = (
            0.6 * velocities + 0.7 * rng.random((3, 2)) * (personal - positions)
            + 0.8 * rng.random((3, 2)) * (global_position - positions)
        )
        positions = np.clip(positions + velocities, 0, upper)
        proposals = algorithm.ask()
        np.testing.assert_allclose(algorithm._velocities, velocities)
        np.testing.assert_allclose(algorithm._positions, positions)
        assert [p.genotype for p in proposals] == [tuple(row) for row in np.rint(positions).astype(int)]
        algorithm.tell(batch(proposals, [-10.0, -10.0, -10.0]))
    assert algorithm.best_individuals()[0] == first[1]


def test_projection_rounds_clips_and_keeps_singletons():
    algorithm = configured(swarm_size=3, w=1, c1=0, c2=0)
    initial = algorithm.ask()
    algorithm.tell(batch(initial, ["failed"] * 3))
    algorithm._positions[:] = [[0.4, 0], [1.6, 0], [5.8, 0]]
    algorithm._velocities[:] = [[-10, 0], [0, 0], [10, 0]]
    proposals = algorithm.ask()
    assert [p.genotype for p in proposals] == [(0, 0), (2, 0), (6, 0)]
    assert np.all(algorithm._velocities[:, 1] == 0)


def test_failures_invalid_objectives_and_negative_scores_do_not_contaminate():
    algorithm = configured(swarm_size=3, seed=3)
    first = algorithm.ask()
    algorithm.tell(batch(first, ["failed", "invalid", "failed"]))
    assert algorithm.best_individuals() == ()
    assert np.all(algorithm._personal_scores == -np.inf)
    second = algorithm.ask()
    algorithm.tell(batch(second, [-100.0, "invalid", -200.0]))
    personal = algorithm._personal_positions.copy()
    assert algorithm.best_individuals()[0] == second[0]
    third = algorithm.ask()
    algorithm.tell(batch(third, ["failed", "failed", "invalid"]))
    np.testing.assert_array_equal(personal, algorithm._personal_positions)
    assert algorithm.best_individuals()[0] == second[0]


def test_protocol_reordering_and_atomic_validation():
    algorithm = configured(swarm_size=2)
    with pytest.raises(RuntimeError, match="pending"):
        algorithm.tell(EvaluatedBatch((), ("score",)))
    proposals = algorithm.ask()
    with pytest.raises(RuntimeError, match="tell"):
        algorithm.ask()
    valid = batch(proposals, [-2.0, -1.0])
    foreign = batch(configured(swarm_size=2).ask(), [1.0, 2.0])
    changed = replace(proposals[1], metadata={"tampered": True})
    missing_score = replace(valid.items[1].objective_values, aggregate_score=None)
    bad_batches = (
        replace(valid, items=valid.items[:1]), foreign,
        batch((proposals[0], changed), [1.0, 2.0]),
        replace(valid, items=(valid.items[0], replace(valid.items[1], objective_values=missing_score))),
        EvaluatedBatch((), ("wrong",)),
    )
    for invalid in bad_batches:
        with pytest.raises(ValueError):
            algorithm.tell(invalid)
        assert algorithm.best_individuals() == ()
        assert np.all(algorithm._personal_scores == -np.inf)
    with pytest.raises(ValueError, match="Duplicate"):
        replace(valid, items=(valid.items[0], valid.items[0]))
    algorithm.tell(replace(valid, items=tuple(reversed(valid.items))))
    assert algorithm.best_individuals()[0] == proposals[1]
    with pytest.raises(RuntimeError, match="pending"):
        algorithm.tell(valid)


def test_in_place_proposal_mutation_is_rejected():
    algorithm = configured(swarm_size=1)
    proposals = algorithm.ask()
    original = deepcopy(proposals)
    proposals[0].values["design"]["x"] = "tampered"
    with pytest.raises(ValueError, match="proposal"):
        algorithm.tell(batch(proposals, [1.0]))
    algorithm.tell(batch(original, [1.0]))


@pytest.mark.parametrize("scope", ["batch", "cumulative"])
def test_unstable_normalization_requires_stable_scalarizer(scope):
    context = SearchContext(space(), objectives().schema, True, True, scope)
    with pytest.raises(ValueError, match="global_best_scalarizer"):
        ParticleSwarmSearch().configure(context)
    algorithm = ParticleSwarmSearch(
        swarm_size=2, global_best_scalarizer=IdentityScalarizer(),
        minfunc=None, minstep=None,
    )
    algorithm.configure(context)
    first = algorithm.ask()
    algorithm.tell(batch(first, [-1.0, -3.0], aggregates=[0.0, 1.0]))
    second = algorithm.ask()
    algorithm.tell(batch(second, [-2.0, -4.0], aggregates=[100.0, 200.0]))
    assert algorithm.best_individuals()[0] == first[0]
    np.testing.assert_array_equal(algorithm._personal_scores, [-1.0, -3.0])


class NonfiniteScalarizer(Scalarizer):
    def scalarize(self, objective_names, values):
        return values[0] if values[0] < 2 else float("nan")


def test_nonfinite_stable_score_does_not_partially_commit():
    algorithm = configured(swarm_size=2, global_best_scalarizer=NonfiniteScalarizer())
    proposals = algorithm.ask()
    with pytest.raises(ValueError, match="finite"):
        algorithm.tell(batch(proposals, [1.0, 2.0]))
    assert algorithm.best_individuals() == ()
    assert np.all(algorithm._personal_scores == -np.inf)
    algorithm.tell(batch(proposals, [0.0, 1.0]))


@pytest.mark.parametrize("criterion", ["minfunc", "minstep"])
def test_convergence_only_on_strict_post_initial_improvement(criterion):
    algorithm = ParticleSwarmSearch(
        swarm_size=1, w=0, c1=0, c2=0, max_generations=10,
        minfunc=0.1 if criterion == "minfunc" else None,
        minstep=0.1 if criterion == "minstep" else None,
    )
    algorithm.configure(SearchContext(space(), objectives().schema, has_scalarizer=True))
    algorithm.tell(batch(algorithm.ask(), [1.0]))
    assert not algorithm.should_stop()
    algorithm.tell(batch(algorithm.ask(), [1.0]))
    assert not algorithm.should_stop()
    algorithm.tell(batch(algorithm.ask(), [1.01]))
    assert algorithm.should_stop()
    assert algorithm.ask() == ()


@pytest.mark.parametrize("limits, expected", [
    ({"max_generations": 0}, []),
    ({"max_evaluations": 0}, []),
    ({"max_generations": 2}, [3, 3]),
    ({"max_evaluations": 4}, [3, 1]),
    ({"max_evaluations": 1}, [1]),
])
def test_limits_and_singleton_space(limits, expected):
    algorithm = ParticleSwarmSearch(swarm_size=3, minfunc=None, minstep=None, **limits)
    algorithm.configure(SearchContext(space(1), objectives().schema, has_scalarizer=True))
    sizes = []
    while not algorithm.should_stop():
        proposals = algorithm.ask()
        sizes.append(len(proposals))
        assert all(p.genotype == (0, 0) for p in proposals)
        assert len({p.id for p in proposals}) == len(proposals)
        algorithm.tell(batch(proposals, [0.0] * len(proposals)))
    assert sizes == expected


def test_seed_reproducibility():
    left = configured(swarm_size=5, seed=123)
    right = configured(swarm_size=5, seed=123)
    for _ in range(4):
        a, b = left.ask(), right.ask()
        assert [p.genotype for p in a] == [p.genotype for p in b]
        scores = [float(sum(p.genotype)) for p in a]
        left.tell(batch(a, scores))
        right.tell(batch(b, scores))
        np.testing.assert_array_equal(left._positions, right._positions)


@pytest.mark.parametrize("kwargs", [
    {"swarm_size": 0}, {"swarm_size": True}, {"max_generations": -1},
    {"max_evaluations": 1.5}, {"seed": -1}, {"seed": True},
    {"w": float("inf")}, {"c1": -1}, {"c2": True},
    {"minfunc": -1}, {"minstep": float("nan")},
])
def test_configuration_validation(kwargs):
    with pytest.raises(ValueError):
        ParticleSwarmSearch(**kwargs)


def test_context_and_checkpoint_contract():
    algorithm = ParticleSwarmSearch()
    with pytest.raises(RuntimeError, match="configured"):
        algorithm.ask()
    with pytest.raises(ValueError, match="schema"):
        algorithm.configure(SearchContext(space()))
    context = SearchContext(space(), objectives().schema, has_scalarizer=True)
    algorithm.configure(context)
    algorithm.configure(context)
    with pytest.raises(RuntimeError, match="different context"):
        algorithm.configure(replace(context, search_space=space()))
    assert not algorithm.supports_checkpointing
    for method in (algorithm.checkpoint_state, algorithm.checkpoint_signature):
        with pytest.raises(CheckpointNotSupportedError):
            method()
    with pytest.raises(CheckpointNotSupportedError):
        algorithm.restore_checkpoint_state({}, search_space=context.search_space)
