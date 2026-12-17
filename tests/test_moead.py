"""Real pymoo MOEA/D and synthetic GENIO workflow regressions."""

from dataclasses import replace
from copy import deepcopy

import numpy as np
import pytest
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.core.individual import Individual as PymooIndividual

from genio.algorithm.base import SearchContext
from genio.algorithm.moead import MOEADSearch
from genio.checkpoint.errors import CheckpointNotSupportedError
from genio.core.evaluation import Evaluation
from genio.core.individual import StageChoice
from genio.core.result import Result, ResultStatus
from genio.evaluation.step import EvaluationStep
from genio.evaluation.task import EvaluationOutput, EvaluationTask
from genio.evaluation.workflow import EvaluationWorkflow
from genio.objective.base import MetricObjective, ObjectiveSet
from genio.objective.runtime import EvaluatedBatch
from genio.search_space.space import SearchSpace
from genio.search_space.spec import DesignDimensionSpec, SearchScenarioSpec, SlotSpec
from genio.session.optimization import OptimizationSession


def _space():
    return SearchSpace.from_scenario(SearchScenarioSpec(
        id="moead-test",
        slots=(SlotSpec(0, (
            StageChoice(0, "first", {"size": 1}),
            StageChoice(0, "first", {"size": 9}),
            StageChoice(0, "second", {}),
        )),),
        design_spaces={"model": {
            "mode": DesignDimensionSpec(("red", "green", "blue", "black")),
            "fixed": DesignDimensionSpec((True,)),
        }},
        domain_order=("pipeline", "model"),
    ))


def _objectives():
    return ObjectiveSet((
        MetricObjective("synthetic.cost", "minimize", name="cost"),
        MetricObjective("synthetic.quality", "maximize", name="quality"),
    ))


def _algorithm(**kwargs):
    config = dict(
        population_size=4, max_generations=3, seed=17,
        reference_directions=((0, 1), (1 / 3, 2 / 3), (2 / 3, 1 / 3), (1, 0)),
    )
    config.update(kwargs)
    return MOEADSearch(**config)


def _configured(**kwargs):
    space = _space()
    objectives = _objectives()
    algorithm = _algorithm(**kwargs)
    algorithm.configure(SearchContext(space, objectives.schema))
    return space, objectives.bind(), algorithm


def _batch(runtime, individuals, *, mode="valid", reverse=False):
    evaluations = []
    for individual in individuals:
        value = float(individual.search_index)
        if mode == "failed":
            result = Result.failed(individual.id, "synthetic failure", {
                "synthetic.cost": -1e10, "synthetic.quality": 1e10,
            })
        else:
            metrics = {"synthetic.cost": value, "synthetic.quality": value}
            if mode == "invalid":
                metrics["synthetic.cost"] = float("nan")
            result = Result.success(individual.id, metrics)
        evaluations.append(Evaluation(individual, result))
    if reverse:
        evaluations.reverse()
    return runtime.evaluate_batch(evaluations)


class SyntheticTask(EvaluationTask):
    def run(self, context):
        value = float(self.individual.search_index)
        return EvaluationOutput(metrics={"cost": value, "quality": value})


def test_real_session_with_sequential_offspring(tmp_path):
    algorithm = _algorithm()
    session = OptimizationSession(
        search_space=_space(), algorithm=algorithm,
        evaluation_workflow=EvaluationWorkflow((EvaluationStep("synthetic", SyntheticTask),)),
        objective_set=_objectives(), work_dir=tmp_path, max_workers=2,
        show_progress=False,
    )
    result = session.run()
    assert len(result.evaluations) == 12
    assert all(e.result.status is ResultStatus.SUCCESS for e in result.evaluations)
    assert result.best_individuals
    assert isinstance(algorithm._algorithm, MOEAD)
    assert not algorithm._problem.has_constraints()
    generations = [e.individual.metadata["algorithm"]["generation"] for e in result.evaluations]
    assert generations == [1] * 4 + [2] * 4 + [3] * 4
    assert algorithm._algorithm.evaluator.n_eval == 12
    assert algorithm.ask() == ()


def test_initialization_order_minimax_and_singleton_protocol():
    _, runtime, algorithm = _configured(initial_population=((0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 1, 0)))
    initial = algorithm.ask()
    batch = _batch(runtime, initial, reverse=True)
    algorithm.tell(batch)
    expected = [(float(i.search_index), -float(i.search_index)) for i in initial]
    np.testing.assert_array_equal(algorithm._algorithm.pop.get("F"), expected)
    assert tuple(algorithm._algorithm.pop.get("genio_id")) == tuple(i.id for i in initial)
    offspring = algorithm.ask()
    assert len(offspring) == 1
    assert isinstance(algorithm._pending, PymooIndividual)
    algorithm.tell(_batch(runtime, offspring))
    assert algorithm.best_individuals()


@pytest.mark.parametrize("mode", ["failed", "invalid"])
def test_failed_initialization_recovers_without_nan_or_failed_best(mode):
    _, runtime, algorithm = _configured()
    failed = algorithm.ask()
    with np.errstate(all="raise"):
        algorithm.tell(_batch(runtime, failed, mode=mode))
        assert algorithm.best_individuals() == ()
        assert np.isinf(algorithm._algorithm.ideal).all()
        valid = algorithm.ask()
        algorithm.tell(_batch(runtime, valid))
        assert np.isfinite(algorithm._algorithm.ideal).all()
        assert algorithm.best_individuals() == valid
        ideal = algorithm._algorithm.ideal.copy()
        while not algorithm.should_stop():
            asked = algorithm.ask()
            algorithm.tell(_batch(runtime, asked, mode=mode))
            assert algorithm.best_individuals() == valid
            np.testing.assert_array_equal(algorithm._algorithm.ideal, ideal)
    assert not {i.id for i in failed} & {i.id for i in algorithm.best_individuals()}


def test_mixed_failures_cannot_enter_best():
    _, runtime, algorithm = _configured(max_generations=1)
    asked = algorithm.ask()
    valid = _batch(runtime, asked[:2])
    failed = _batch(runtime, asked[2:3], mode="failed")
    invalid = _batch(runtime, asked[3:], mode="invalid")
    algorithm.tell(EvaluatedBatch(valid.items + failed.items + invalid.items, valid.objective_names))
    assert algorithm.best_individuals()
    assert {i.id for i in algorithm.best_individuals()} <= {i.id for i in asked[:2]}


def test_rejected_tell_can_be_retried_without_advancing():
    space, runtime, algorithm = _configured()
    with pytest.raises(RuntimeError, match="pending"):
        algorithm.tell(_batch(runtime, ()))
    asked = algorithm.ask()
    with pytest.raises(RuntimeError, match="tell"):
        algorithm.ask()
    valid = _batch(runtime, asked)
    wrong_individual = space.from_genotype((0, 0, 0))
    wrong_id = _batch(runtime, (wrong_individual,) + asked[1:])
    altered = replace(asked[0], metadata={"changed": True})
    wrong_content = _batch(runtime, (altered,) + asked[1:])
    wrong_schema = EvaluatedBatch(
        tuple(replace(item, objective_values=replace(item.objective_values, names=("other", "quality"))) for item in valid),
        ("other", "quality"),
    )
    for rejected in (replace(valid, items=valid.items[:-1]), wrong_id, wrong_content, wrong_schema):
        with pytest.raises(ValueError):
            algorithm.tell(rejected)
        assert algorithm._algorithm.evaluator.n_eval == 0
        assert algorithm._completed_generations == 0
        assert algorithm._pending_individuals == asked
    algorithm.tell(replace(valid, items=tuple(reversed(valid.items))))
    assert algorithm._algorithm.evaluator.n_eval == 4
    assert len(algorithm.ask()) == 1


def test_mutable_proposals_and_best_do_not_alias_internal_state():
    _, runtime, algorithm = _configured(max_generations=1)
    asked = algorithm.ask()
    originals = deepcopy(asked)
    asked[0].metadata["algorithm"]["generation"] = 999
    with pytest.raises(ValueError, match="does not match its proposal"):
        algorithm.tell(_batch(runtime, asked))
    assert algorithm._algorithm.evaluator.n_eval == 0
    algorithm.tell(_batch(runtime, originals))
    originals[0].metadata["algorithm"]["generation"] = 123
    best = algorithm.best_individuals()
    assert all(individual.metadata["algorithm"]["generation"] == 1 for individual in best)
    for individual in best:
        individual.metadata["algorithm"]["generation"] = 456
    assert all(individual.metadata["algorithm"]["generation"] == 1 for individual in algorithm.best_individuals())


@pytest.mark.parametrize("generations", [0, 1, 2, 4])
def test_exact_generation_budget(generations):
    _, runtime, algorithm = _configured(max_generations=generations)
    sizes = []
    while not algorithm.should_stop():
        asked = algorithm.ask()
        sizes.append(len(asked))
        algorithm.tell(_batch(runtime, asked))
    assert sum(sizes) == 4 * generations
    assert sizes == ([] if generations == 0 else [4] + [1] * (4 * (generations - 1)))
    assert algorithm.ask() == ()


def test_reproducibility_bounds_and_duplicate_search_space():
    def run(seed):
        space, runtime, algorithm = _configured(seed=seed, max_generations=6, mutation_probability=1.0)
        genotypes = []
        while not algorithm.should_stop():
            asked = algorithm.ask()
            for individual in asked:
                genotype = space.to_genotype(individual)
                assert all(0 <= gene < length for gene, length in zip(genotype, space.genotype_lengths, strict=True))
                genotypes.append(genotype)
            algorithm.tell(_batch(runtime, asked, reverse=True))
        return genotypes
    assert run(42) == run(42)
    assert run(42) != run(43)
    # MOEA/D is allowed to hold many copies of the same categorical genotype.
    _, runtime, algorithm = _configured(initial_population=((0, 0, 0),) * 4)
    algorithm.tell(_batch(runtime, algorithm.ask()))
    assert len(algorithm.best_individuals()) == 1


def test_generated_three_objective_reference_directions():
    objectives = ObjectiveSet(tuple(MetricObjective(f"f{i}", "minimize") for i in range(3)))
    algorithm = MOEADSearch(population_size=5, max_generations=2, seed=3)
    space = _space()
    algorithm.configure(SearchContext(space, objectives.schema))
    runtime = objectives.bind()
    initialization = True
    while not algorithm.should_stop():
        asked = algorithm.ask()
        evaluations = [Evaluation(
            i,
            Result.failed(i.id, "initial failure") if initialization else
            Result.success(i.id, {f"f{k}": float(i.search_index + k) for k in range(3)}),
        ) for i in asked]
        # Default PBI decomposition (three objectives) must also recover safely.
        with np.errstate(all="raise"):
            algorithm.tell(runtime.evaluate_batch(evaluations))
        initialization = False
    assert algorithm._algorithm.ref_dirs.shape == (5, 3)
    assert algorithm.best_individuals()


def test_complete_search_on_singleton_space():
    space = SearchSpace.from_scenario(SearchScenarioSpec(
        id="singleton", design_spaces={"model": {
            "fixed": DesignDimensionSpec(("only",)),
        }},
    ))
    objectives = _objectives()
    runtime = objectives.bind()
    algorithm = _algorithm(mutation_probability=1.0)
    algorithm.configure(SearchContext(space, objectives.schema))
    while not algorithm.should_stop():
        asked = algorithm.ask()
        assert all(space.to_genotype(i) == (0,) for i in asked)
        algorithm.tell(_batch(runtime, asked))
    assert len(algorithm.best_individuals()) == 1
    assert algorithm._algorithm.evaluator.n_eval == 12


def test_precomputed_minimization_not_raw_metrics_is_authoritative():
    _, runtime, algorithm = _configured(max_generations=1)
    asked = algorithm.ask()
    batch = _batch(runtime, asked)
    modified = replace(batch, items=tuple(
        replace(item, objective_values=replace(
            item.objective_values, minimize=(float(position), -float(position * 10))
        )) for position, item in enumerate(batch)
    ))
    algorithm.tell(replace(modified, items=tuple(reversed(modified.items))))
    np.testing.assert_array_equal(
        algorithm._algorithm.pop.get("F"), [(i, -i * 10) for i in range(4)]
    )


@pytest.mark.parametrize("config", [
    {"population_size": 0}, {"population_size": 1}, {"population_size": True},
    {"max_generations": -1}, {"max_generations": 1.5},
    {"n_neighbors": 1}, {"n_neighbors": True},
    {"prob_neighbor_mating": float("nan")}, {"prob_neighbor_mating": True},
    {"crossover_probability": 1.1}, {"mutation_probability": -1},
    {"balanced_initialization": 1}, {"seed": -1},
    {"initial_population": ((0,),)}, {"initial_population": ((False,),) * 4},
    {"reference_directions": ((0, 1),) * 4},
    {"reference_directions": ((-1, 2), (0, 1), (1, 0), (0.5, 0.5))},
])
def test_invalid_configuration(config):
    with pytest.raises(ValueError):
        _algorithm(**config)


def test_context_initial_bounds_and_no_checkpoint():
    algorithm = _algorithm()
    with pytest.raises(RuntimeError, match="configured"):
        algorithm.ask()
    with pytest.raises(TypeError):
        algorithm.configure(None)
    with pytest.raises(ValueError, match="two objectives"):
        algorithm.configure(SearchContext(_space()))
    with pytest.raises(ValueError, match="two objectives"):
        algorithm.configure(SearchContext(_space(), ObjectiveSet((MetricObjective("one", "minimize"),)).schema))
    context = SearchContext(_space(), _objectives().schema)
    algorithm.configure(context)
    algorithm.configure(context)
    with pytest.raises(RuntimeError, match="different context"):
        algorithm.configure(replace(context, search_space=_space()))
    assert not algorithm.supports_checkpointing
    with pytest.raises(CheckpointNotSupportedError):
        algorithm.checkpoint_state()
    with pytest.raises(CheckpointNotSupportedError):
        algorithm.checkpoint_signature()
    with pytest.raises(CheckpointNotSupportedError):
        algorithm.restore_checkpoint_state({}, search_space=context.search_space)
    _, _, invalid = _configured(initial_population=((3, 0, 0),) * 4)
    with pytest.raises(ValueError):
        invalid.ask()
    assert invalid._algorithm is None
    three_objectives = ObjectiveSet(tuple(
        MetricObjective(f"f{i}", "minimize") for i in range(3)
    ))
    with pytest.raises(ValueError, match="columns"):
        _algorithm().configure(SearchContext(_space(), three_objectives.schema))
    with pytest.raises(ValueError, match="cover all objectives"):
        MOEADSearch(population_size=2).configure(
            SearchContext(_space(), three_objectives.schema)
        )
