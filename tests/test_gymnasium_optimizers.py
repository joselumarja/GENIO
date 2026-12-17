"""RL adapters tested without installing gymnasium, PyTorch or RL backends."""

import os
import subprocess
import sys
from dataclasses import replace
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from genio.algorithm.base import SearchContext
from genio.algorithm.gymnasium_optimizer import GymnasiumSearch
from genio.algorithm.mo_gymnasium_optimizer import MOGymnasiumSearch
from genio.checkpoint.errors import CheckpointNotSupportedError
from genio.core.evaluation import Evaluation
from genio.core.result import Result
from genio.evaluation.step import EvaluationStep
from genio.evaluation.task import EvaluationOutput, EvaluationTask
from genio.evaluation.workflow import EvaluationWorkflow
from genio.objective.base import MetricObjective, ObjectiveSet
from genio.objective.base import ObjectiveDescriptor, ObjectiveSchema, OptimizationDirection
from genio.objective.runtime import EvaluatedBatch, EvaluatedIndividual, ObjectiveEvaluationStatus, ObjectiveValues
from genio.search_space.space import SearchSpace
from genio.search_space.spec import DesignDimensionSpec, SearchScenarioSpec
from genio.objective.scalarization import WeightedMeanScalarizer
from genio.session.optimization import OptimizationSession


def context(multi=False, lengths=(1, 3, 2), **kwargs):
    space = SearchSpace.from_scenario(SearchScenarioSpec(
        id="rl-test", design_spaces={"design": {
            str(i): DesignDimensionSpec(tuple(range(n))) for i, n in enumerate(lengths)
        }},
    ))
    schema = ObjectiveSchema(tuple(
        ObjectiveDescriptor(f"objective-{i}", OptimizationDirection.MAXIMIZE if i % 2 == 0
                            else OptimizationDirection.MINIMIZE)
        for i in range(3 if multi else 1)
    ))
    return SearchContext(space, schema, has_scalarizer=not multi, **kwargs)


def batch(search, individual, values=None, status="valid", score=None):
    names = search.context.objective_schema.names
    if status == "valid":
        raw = tuple(values or (1.0,) * len(names))
        maximize = tuple(x if direction is OptimizationDirection.MAXIMIZE else -x
                         for x, direction in zip(raw, search.context.objective_schema.directions))
        objectives = ObjectiveValues(names, raw, tuple(-x for x in maximize), maximize,
                                     aggregate_score=score if score is not None else sum(maximize))
        result = Result.success(individual.id)
        state = ObjectiveEvaluationStatus.VALID
        error = None
    else:
        objectives = None
        result = Result.failed(individual.id, "failed") if status == "failed" else Result.success(individual.id)
        state = (ObjectiveEvaluationStatus.EVALUATION_FAILED if status == "failed"
                 else ObjectiveEvaluationStatus.INVALID_OBJECTIVES)
        error = "invalid"
    item = EvaluatedIndividual(Evaluation(individual, result), objectives, state, error)
    return EvaluatedBatch((item,), names)


@pytest.fixture
def fake_rl(monkeypatch):
    """Small API-faithful fake exercising the real env and worker, not ask/tell mocks."""
    instances = []

    class Env:
        def reset(self, *, seed=None):
            self.np_random = np.random.default_rng(seed)

        @property
        def unwrapped(self):
            return self

        def close(self):
            pass

    class Box:
        def __init__(self, low, high, shape, dtype):
            self.shape, self.dtype = shape, np.dtype(dtype)
            self.low, self.high = low, high

        def contains(self, value):
            value = np.asarray(value)
            return (value.shape == self.shape and value.dtype == self.dtype
                    and np.all(value >= self.low) and np.all(value <= self.high))

    class Discrete:
        def __init__(self, n):
            self.n = n
            self.seed(0)

        def seed(self, seed):
            self.rng = np.random.default_rng(seed)

        def sample(self):
            return self.rng.integers(self.n)

        def contains(self, value):
            return isinstance(value, (int, np.integer)) and 0 <= value < self.n

    class MultiDiscrete(Discrete):
        def __init__(self, nvec):
            self.nvec = np.asarray(nvec)
            self.seed(0)

        def sample(self):
            return self.rng.integers(self.nvec)

        def contains(self, value):
            return (np.asarray(value).shape == self.nvec.shape
                    and np.issubdtype(np.asarray(value).dtype, np.integer)
                    and np.all(value >= 0) and np.all(value < self.nvec))

    gym = ModuleType("gymnasium")
    gym.Env = Env
    gym.spaces = SimpleNamespace(Box=Box, Discrete=Discrete, MultiDiscrete=MultiDiscrete)
    gym.envs = SimpleNamespace(registration=SimpleNamespace(EnvSpec=lambda name: SimpleNamespace(id=name)))
    monkeypatch.setitem(sys.modules, "gymnasium", gym)

    class Backend:
        def __init__(self, *args, env=None, **kwargs):
            self.env = env if env is not None else args[1]
            self.kwargs = kwargs
            self.rewards = []
            self.replay_buffer = SimpleNamespace(actions=np.zeros((4, 1), dtype=np.uint8))
            instances.append(self)

        def loop(self, steps):
            obs, _ = self.env.reset(seed=self.kwargs["seed"])
            assert self.env.observation_space.contains(obs)
            for _ in range(steps):
                action = self.env.action_space.sample()
                obs, reward, terminated, truncated, info = self.env.step(action)
                assert self.env.observation_space.contains(obs)
                assert terminated and not truncated and info == {}
                if hasattr(self.env, "reward_space"):
                    assert self.env.reward_space.contains(reward)
                self.rewards.append(reward)

        def learn(self, total_timesteps):
            # Deliberately overshoot like SB3's complete rollout collection.
            self.loop(total_timesteps + 5)

        def train(self, total_timesteps, eval_env=None, **kwargs):
            self.train_kwargs = kwargs
            if "timesteps_per_iter" in kwargs:
                assert eval_env is self.env
                assert kwargs["checkpoints"] is False
                # Selection/evaluation episodes are visible GENIO proposals,
                # and the budget can stop a cycle before its training phase.
                self.loop(1)
                self.loop(total_timesteps + 2)
                return
            assert eval_env is None
            if "scaling_factor" in self.kwargs:
                assert len(self.kwargs["scaling_factor"]) == self.env.reward_dim + 1
                self.save()
                assert self.evaluate() == ((), (), ())
            else:
                assert self.replay_buffer.actions.dtype == np.int64
            self.loop(total_timesteps)

        def save(self):
            raise AssertionError("Hidden save must be disabled")

        def evaluate(self):
            raise AssertionError("Hidden evaluation must be disabled")

    for module_name, class_name in (
        ("stable_baselines3", "PPO"),
        ("morl_baselines.multi_policy.pcn.pcn", "PCN"),
        ("morl_baselines.multi_policy.envelope.envelope", "Envelope"),
        ("morl_baselines.multi_policy.gpi_pd.gpi_pd", "GPIPD"),
    ):
        module = ModuleType(module_name)
        setattr(module, class_name, Backend)
        monkeypatch.setitem(sys.modules, module_name, module)
    return instances


@pytest.mark.parametrize("kind", ["PPO", "PCN", "ENVELOPE_Q-LEARNING", "GPIPD"])
def test_real_bridge_exact_budget_and_reward_shapes(fake_rl, kind):
    multi = kind != "PPO"
    search = (MOGymnasiumSearch(total_steps=7, algorithm=kind, seed=13) if multi
              else GymnasiumSearch(total_steps=7, seed=13))
    search.configure(context(multi))
    with search:
        for index in range(7):
            assert not search.should_stop()
            individual, = search.ask()
            assert individual.genotype[0] == 0
            assert search.context.search_space.to_genotype(individual) == individual.genotype
            search.tell(batch(search, individual, (index, -index, index + 1) if multi else (index,)))
        assert search.should_stop()
        assert search.ask() == ()
        assert not search._worker.is_alive()
    model = fake_rl[0]
    assert len(model.rewards) == 7
    assert model.kwargs["seed"] == 13
    if multi:
        np.testing.assert_equal(model.rewards[-1], [6, 6, 7])
    else:
        assert model.rewards[-1] == 6


def test_tell_validation_retains_pending(fake_rl):
    search = GymnasiumSearch(total_steps=1)
    search.configure(context())
    with search:
        individual, = search.ask()
        with pytest.raises(RuntimeError, match="tell"):
            search.ask()
        correct = batch(search, individual)
        for bad in (EvaluatedBatch((), correct.objective_names),
                    batch(search, replace(individual, id="wrong")),
                    batch(search, replace(individual, metadata={"changed": True})),
                    replace(correct, objective_names=("other",), items=())):
            with pytest.raises(ValueError):
                search.tell(bad)
            assert search._pending == individual
            assert search._completed == 0
        missing_scalar = replace(correct[0].objective_values, aggregate_score=None)
        with pytest.raises(ValueError, match="aggregate"):
            search.tell(replace(correct, items=(replace(correct[0], objective_values=missing_scalar),)))
        search.tell(correct)
        with pytest.raises(RuntimeError, match="pending"):
            search.tell(correct)


@pytest.mark.parametrize("multi", [False, True])
def test_failure_penalty_invalid_objectives_and_best(fake_rl, multi):
    search = (MOGymnasiumSearch(total_steps=3, failure_penalty=-123) if multi
              else GymnasiumSearch(total_steps=3, failure_penalty=-123))
    search.configure(context(multi))
    with search:
        for state in ("failed", "invalid", "valid"):
            individual, = search.ask()
            search.tell(batch(search, individual, status=state))
        assert search.best_individuals() == (individual,)
    for reward in fake_rl[0].rewards[:2]:
        np.testing.assert_equal(reward, [-123] * 3 if multi else -123)


def test_dynamic_pareto_archive_not_sum(fake_rl):
    search = MOGymnasiumSearch(total_steps=4)
    search.configure(context(True))
    individuals = []
    with search:
        for reward in ((100, -1, 0), (0, -100, 1), (0, 0, 0), (101, -2, 0)):
            individual, = search.ask()
            individuals.append(individual)
            search.tell(batch(search, individual, reward))
    assert search.best_individuals() == (individuals[1], individuals[3])


@pytest.mark.parametrize("multi", [False, True])
def test_mutated_proposals_are_rejected_and_best_is_isolated(fake_rl, multi):
    search = MOGymnasiumSearch(total_steps=1) if multi else GymnasiumSearch(total_steps=1)
    search.configure(context(multi))
    with search:
        individual, = search.ask()
        original = deepcopy(individual)
        individual.metadata["algorithm"]["step"] = 999
        with pytest.raises(ValueError, match="pending proposal"):
            search.tell(batch(search, individual))
        assert search._completed == 0
        search.tell(batch(search, original))
        best, = search.best_individuals()
        best.metadata["algorithm"]["step"] = 123
        assert search.best_individuals() == (original,)


class RLTask(EvaluationTask):
    def run(self, context):
        value = float(self.individual.search_index)
        return EvaluationOutput(metrics={"gain": value, "cost": value + 1})


@pytest.mark.parametrize("multi", [False, True])
def test_complete_session_with_external_evaluation(fake_rl, tmp_path, multi):
    search = MOGymnasiumSearch(total_steps=3) if multi else GymnasiumSearch(total_steps=3)
    objectives = (
        MetricObjective("rl.gain", "maximize", name="gain"),
        MetricObjective("rl.cost", "minimize", name="cost"),
    )
    session = OptimizationSession(
        search_space=context().search_space, algorithm=search,
        evaluation_workflow=EvaluationWorkflow((EvaluationStep("rl", RLTask),)),
        objective_set=ObjectiveSet(
            objectives if multi else objectives[:1],
            scalarizer=None if multi else WeightedMeanScalarizer({"gain": 1.0}),
        ),
        work_dir=tmp_path, max_workers=1, show_progress=False,
    )
    result = session.run()
    assert len(result.evaluations) == 3
    assert result.best_individuals
    assert search._completed == 3
    assert search._closed
    assert not search._worker.is_alive()


def test_close_releases_pending_worker(fake_rl):
    search = GymnasiumSearch(total_steps=50)
    search.configure(context())
    search.ask()
    search.close()
    search.close()
    assert not search._worker.is_alive()
    assert search.should_stop()
    assert search.ask() == ()


@pytest.mark.parametrize("after_reward", [False, True])
def test_worker_errors_propagate(fake_rl, after_reward):
    class Broken(GymnasiumSearch):
        def _train(self, env):
            if after_reward:
                env.step(env.action_space.sample())
            raise LookupError("backend exploded")

    search = Broken(total_steps=1)
    search.configure(context())
    with search:
        with pytest.raises(RuntimeError, match="worker failed") as caught:
            individual, = search.ask()
            search.tell(batch(search, individual))
        assert isinstance(caught.value.__cause__, LookupError)


def test_early_backend_exit_is_error(fake_rl):
    class Early(GymnasiumSearch):
        def _train(self, env):
            pass

    search = Early(total_steps=5)
    search.configure(context())
    with search, pytest.raises(RuntimeError) as caught:
        search.ask()
    assert "before exhausting" in str(caught.value.__cause__)


@pytest.mark.parametrize("kind", [GymnasiumSearch, MOGymnasiumSearch])
def test_zero_budget_needs_no_dependencies(kind):
    search = kind(total_steps=0)
    search.configure(context(kind is MOGymnasiumSearch))
    assert search.should_stop()
    assert search.ask() == ()
    assert search._worker is None
    with pytest.raises(CheckpointNotSupportedError):
        search.checkpoint_state()


@pytest.mark.parametrize("scope", ["batch", "cumulative", None])
def test_ppo_rejects_noncomparable_normalization(scope):
    with pytest.raises(ValueError, match="fixed normalization"):
        GymnasiumSearch(total_steps=1).configure(context(has_normalizer=True, normalization_scope=scope))


def test_ppo_scalarizer_required_and_fixed_allowed():
    with pytest.raises(ValueError, match="scalarizer"):
        GymnasiumSearch(total_steps=1).configure(replace(context(), has_scalarizer=False))
    GymnasiumSearch(total_steps=1).configure(context(has_normalizer=True, normalization_scope="fixed"))


@pytest.mark.parametrize("kind", ["PCN", "ENVELOPE_Q-LEARNING", "GPIPD"])
def test_discrete_product_guard_before_worker(kind):
    search = MOGymnasiumSearch(total_steps=1, algorithm=kind)
    with pytest.raises(ValueError, match="max_discrete_actions"):
        search.configure(context(True, lengths=(100, 100, 100)))
    assert search._worker is None


def test_factorized_envelope_large_space_and_learning(fake_rl):
    pytest.importorskip("torch")
    runs = []
    for _ in range(2):
        search = MOGymnasiumSearch(total_steps=30, algorithm="FACTORIZED_ENVELOPE_Q-LEARNING",
                                   seed=17, backend_kwargs={"learning_starts": 1, "batch_size": 1, "net_arch": [8]})
        search.configure(context(True, lengths=(2,) * 20))
        actions = []
        with search:
            while not search.should_stop():
                individual, = search.ask()
                actions.append(individual.genotype)
                score = sum(individual.genotype)
                search.tell(batch(search, individual, (score, -score, score)))
        assert all(len(action) == 20 and set(action) <= {0, 1} for action in actions)
        runs.append(actions)
    assert runs[0] == runs[1]
    assert not fake_rl


def test_factorized_envelope_learns_preferred_allele(fake_rl):
    pytest.importorskip("torch")
    search = MOGymnasiumSearch(total_steps=150, algorithm="FACTORIZED_ENVELOPE_Q-LEARNING", seed=17,
                               backend_kwargs={"initial_epsilon": 0.2, "learning_starts": 1,
                                               "batch_size": 8, "learning_rate": 0.01, "net_arch": [8]})
    search.configure(context(True, lengths=(2,)))
    actions = []
    with search:
        while not search.should_stop():
            individual, = search.ask()
            action = individual.genotype[0]
            actions.append(action)
            search.tell(batch(search, individual, (action, -action, action)))
    assert sum(actions[-50:]) >= 35


def test_factorized_replay_updates_with_sampled_preferences(fake_rl, monkeypatch):
    torch = pytest.importorskip("torch")
    updates, inputs = [], []
    original_step = torch.optim.Adam.step
    original_forward = torch.nn.Linear.forward

    def step(optimizer, *args, **kwargs):
        updates.append(1)
        return original_step(optimizer, *args, **kwargs)

    def forward(layer, value):
        if layer.in_features == 4 and value.ndim == 2:
            inputs.append(value.detach().clone())
        return original_forward(layer, value)

    monkeypatch.setattr(torch.optim.Adam, "step", step)
    monkeypatch.setattr(torch.nn.Linear, "forward", forward)
    search = MOGymnasiumSearch(total_steps=5, algorithm="FACTORIZED_ENVELOPE_Q-LEARNING",
                               backend_kwargs={"learning_starts": 2, "batch_size": 3,
                                               "num_sample_w": 2, "net_arch": [8]})
    search.configure(context(True, lengths=(2, 2)))
    with search:
        while not search.should_stop():
            individual, = search.ask()
            search.tell(batch(search, individual))
    assert len(updates) == 4
    assert len(inputs) == 4
    assert all(value.shape == (6, 4) for value in inputs)
    assert torch.allclose(inputs[0][:3, 1:], inputs[0][0:1, 1:].expand(3, -1))
    assert not torch.equal(inputs[0][0, 1:], inputs[0][3, 1:])


@pytest.mark.parametrize("kwargs", [
    {"backend_kwargs": {"initial_epsilon": -0.1}}, {"backend_kwargs": {"learning_rate": 0}},
    {"backend_kwargs": {"initial_epsilon": float("nan")}}, {"backend_kwargs": {"batch_size": 0}},
    {"backend_kwargs": {"per": True}},
    {"train_kwargs": {"batch_size": 2}},
])
def test_factorized_envelope_rejects_unsupported_options(kwargs):
    with pytest.raises(ValueError):
        MOGymnasiumSearch(total_steps=1, algorithm="FACTORIZED_ENVELOPE_Q-LEARNING", **kwargs)


def test_original_envelope_passes_study_options(fake_rl):
    search = MOGymnasiumSearch(total_steps=1, algorithm="ENVELOPE_Q-LEARNING",
                              backend_kwargs={"learning_starts": 1, "batch_size": 1})
    search.configure(context(True))
    with search:
        individual, = search.ask()
        search.tell(batch(search, individual))
    assert fake_rl[0].kwargs["learning_starts"] == fake_rl[0].kwargs["batch_size"] == 1
    assert hasattr(fake_rl[0].env.action_space, "n")


def test_factorized_bridge_without_backend(fake_rl):
    class Probe(MOGymnasiumSearch):
        def _train(self, env):
            assert tuple(env.action_space.nvec) == (2,) * 20
            env.step(np.ones(20, dtype=np.int64))

    search = Probe(total_steps=1, algorithm="FACTORIZED_ENVELOPE_Q-LEARNING",
                   backend_kwargs={"learning_starts": 1, "batch_size": 1})
    search.configure(context(True, lengths=(2,) * 20))
    with search:
        individual, = search.ask()
        assert individual.genotype == (1,) * 20
        search.tell(batch(search, individual))


def test_seed_reproducibility(fake_rl):
    runs = []
    for _ in range(2):
        search = GymnasiumSearch(total_steps=5, seed=42)
        search.configure(context())
        run = []
        with search:
            while not search.should_stop():
                individual, = search.ask()
                run.append(individual.genotype)
                search.tell(batch(search, individual))
        runs.append(run)
    assert runs[0] == runs[1]


@pytest.mark.parametrize("kwargs", [
    {"total_steps": -1}, {"total_steps": True}, {"total_steps": 1.5},
    {"seed": -1}, {"seed": True}, {"seed": 2**32},
    {"failure_penalty": float("inf")}, {"failure_penalty": 1e100},
    {"shutdown_timeout": 0}, {"backend_kwargs": {"env": object()}},
])
def test_bad_configuration(kwargs):
    with pytest.raises(ValueError):
        GymnasiumSearch(**({"total_steps": 1} | kwargs))


@pytest.mark.parametrize("module,kind", [
    ("gymnasium", "PPO"), ("stable_baselines3", "PPO"),
    ("morl_baselines.multi_policy.pcn.pcn", "PCN"),
])
def test_missing_optional_dependencies(fake_rl, monkeypatch, module, kind):
    monkeypatch.setitem(sys.modules, module, None)
    search = GymnasiumSearch(total_steps=1) if kind == "PPO" else MOGymnasiumSearch(total_steps=1)
    search.configure(context(kind != "PPO"))
    with search, pytest.raises(RuntimeError) as caught:
        search.ask()
    assert isinstance(caught.value.__cause__, ImportError)
    assert "optional dependency" in str(caught.value.__cause__)


def test_import_does_not_load_rl_dependencies():
    completed = subprocess.run([sys.executable, "-c", """
import sys
class DenyRL:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'gymnasium', 'stable_baselines3', 'morl_baselines', 'torch'}:
            raise AssertionError('Eager optional import: ' + fullname)
sys.meta_path.insert(0, DenyRL())
import genio
from genio.algorithm.gymnasium_optimizer import GymnasiumSearch
from genio.algorithm.mo_gymnasium_optimizer import MOGymnasiumSearch
"""], capture_output=True, text=True, timeout=30,
        env=os.environ | {"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")})
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("kind", ["PPO", "PCN", "ENVELOPE_Q-LEARNING", "FACTORIZED_ENVELOPE_Q-LEARNING", "GPIPD"])
def test_optional_real_backend_smoke(kind, tmp_path, monkeypatch):
    pytest.importorskip("gymnasium")
    if kind == "FACTORIZED_ENVELOPE_Q-LEARNING":
        pytest.importorskip("torch")
    else:
        pytest.importorskip("stable_baselines3" if kind == "PPO" else "morl_baselines")
    if kind not in ("PPO", "FACTORIZED_ENVELOPE_Q-LEARNING"):
        pytest.importorskip({
            "PCN": "morl_baselines.multi_policy.pcn.pcn",
            "ENVELOPE_Q-LEARNING": "morl_baselines.multi_policy.envelope.envelope",
            "GPIPD": "morl_baselines.multi_policy.gpi_pd.gpi_pd",
        }[kind])
    monkeypatch.chdir(tmp_path)
    search = (GymnasiumSearch(total_steps=2, backend_kwargs={"n_steps": 2, "batch_size": 2, "n_epochs": 1})
              if kind == "PPO" else MOGymnasiumSearch(total_steps=2, algorithm=kind,
                  backend_kwargs={"learning_starts": 1, "batch_size": 1} if kind == "FACTORIZED_ENVELOPE_Q-LEARNING" else None))
    search.configure(context(kind != "PPO", lengths=(2,) * 14 if kind == "FACTORIZED_ENVELOPE_Q-LEARNING" else (1, 3, 2)))
    with search:
        while not search.should_stop():
            individual, = search.ask()
            search.tell(batch(search, individual))
    assert search._completed == 2
    assert not search._worker.is_alive()
    assert list(tmp_path.iterdir()) == []
