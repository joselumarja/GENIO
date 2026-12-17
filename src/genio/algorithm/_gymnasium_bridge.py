"""Private synchronous ask/tell bridge for blocking RL training loops.

No RL dependency is imported until a configured search is first asked. Each
environment step is one external evaluation, never a hidden policy evaluation.
"""

from __future__ import annotations

from copy import deepcopy
from math import isfinite
from numbers import Integral, Real
from threading import Condition, Thread

import numpy as np

from genio.algorithm.base import SearchAlgorithm, SearchContext
from genio.objective.runtime import EvaluatedBatch


class _BridgeStop(BaseException):
    """Unwind backend training without being caught as an ordinary RL error."""


class _RLSearch(SearchAlgorithm):
    _multiobjective = False

    def __init__(self, *, total_steps, seed=0, failure_penalty=-1e6,
                 backend_kwargs=None, shutdown_timeout=30.0):
        for name, value in (("total_steps", total_steps), ("seed", seed)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if seed > 2**32 - 1:
            raise ValueError("seed must fit an unsigned 32-bit integer.")
        if (isinstance(failure_penalty, bool) or not isinstance(failure_penalty, Real)
                or not isfinite(failure_penalty) or abs(failure_penalty) > float(np.finfo(np.float32).max)):
            raise ValueError("failure_penalty must be finite and representable as float32.")
        if (isinstance(shutdown_timeout, bool) or not isinstance(shutdown_timeout, Real)
                or not isfinite(shutdown_timeout) or shutdown_timeout <= 0):
            raise ValueError("shutdown_timeout must be positive and finite.")
        self.total_steps = int(total_steps)
        self.seed = int(seed)
        self.failure_penalty = float(failure_penalty)
        self.backend_kwargs = dict(backend_kwargs or {})
        if {"env", "seed", "log", "policy"} & self.backend_kwargs.keys():
            raise ValueError("env, seed, log and policy are controlled by the adapter.")
        self.shutdown_timeout = float(shutdown_timeout)
        self._condition = Condition()
        self._worker = None
        self._request = None
        self._response = None
        self._pending = None
        self._completed = 0
        self._closed = False
        self._done = False
        self._error = None
        self._best = []

    def configure(self, context: SearchContext) -> None:
        if not isinstance(context, SearchContext):
            raise TypeError("context must be a SearchContext.")
        if context.objective_schema is None:
            raise ValueError("RL search requires an objective schema.")
        if self._multiobjective and len(context.objective_schema) < 2:
            raise ValueError("MORL requires at least two objectives.")
        if not self._multiobjective:
            if not context.has_scalarizer:
                raise ValueError("PPO requires a scalarizer.")
            if context.has_normalizer and context.normalization_scope != "fixed":
                raise ValueError("PPO requires fixed normalization for comparable rewards.")
        lengths = context.search_space.genotype_lengths
        if not lengths or any(n <= 0 or n > np.iinfo(np.int64).max for n in lengths):
            raise ValueError("RL search requires non-empty int64 categorical domains.")
        super().configure(context)

    def _make_env(self):
        try:
            import gymnasium as gym
        except ImportError as exc:
            raise ImportError("RL search requires optional dependency gymnasium.") from exc
        owner = self

        class EvaluationEnv(gym.Env):
            metadata = {"render_modes": []}

            def __init__(self):
                self.observation_space = gym.spaces.Box(0, 0, shape=(1,), dtype=np.float32)
                if owner._multiobjective:
                    if getattr(owner, "_factorized_actions", False):
                        self.action_space = gym.spaces.MultiDiscrete(owner.context.search_space.genotype_lengths)
                    else:
                        self.action_space = gym.spaces.Discrete(owner.context.search_space.search_space_size)
                    self.reward_dim = len(owner.context.objective_schema)
                    self.reward_space = gym.spaces.Box(-np.inf, np.inf, shape=(self.reward_dim,), dtype=np.float32)
                else:
                    self.action_space = gym.spaces.MultiDiscrete(owner.context.search_space.genotype_lengths)
                self.spec = gym.envs.registration.EnvSpec("GenioExternalEvaluation-v0")
                self.action_space.seed(owner.seed)

            def reset(self, *, seed=None, options=None):
                super().reset(seed=seed)
                return np.zeros(1, dtype=np.float32), {}

            def step(self, action):
                if not self.action_space.contains(action):
                    raise ValueError(f"Backend produced an invalid action: {action!r}.")
                if owner._multiobjective and not getattr(owner, "_factorized_actions", False):
                    genotype = owner.context.search_space.index_to_genotype(int(action))
                else:
                    genotype = tuple(int(gene) for gene in action)
                reward = owner._exchange(genotype)
                return np.zeros(1, dtype=np.float32), reward, True, False, {}

        return EvaluationEnv()

    def _exchange(self, genotype):
        with self._condition:
            if self._closed or self._completed >= self.total_steps:
                raise _BridgeStop()
            self._request = genotype
            self._condition.notify_all()
            self._condition.wait_for(lambda: self._response is not None or self._closed)
            if self._closed:
                raise _BridgeStop()
            reward = self._response
            self._response = None
            return reward

    def _run_worker(self):
        env = None
        try:
            env = self._make_env()
            self._train(env)
            if not self._closed and self._completed < self.total_steps:
                raise RuntimeError("RL backend stopped before exhausting total_steps.")
        except _BridgeStop:
            pass
        except BaseException as exc:
            with self._condition:
                self._error = exc
        finally:
            try:
                if env is not None:
                    env.close()
            except BaseException as exc:
                with self._condition:
                    if self._error is None:
                        self._error = exc
            finally:
                with self._condition:
                    self._done = True
                    self._condition.notify_all()

    def _raise_worker_error(self):
        if self._error is not None:
            raise RuntimeError("RL backend worker failed.") from self._error

    def ask(self):
        self.context
        with self._condition:
            self._raise_worker_error()
            if self._closed:
                return ()
            if self._pending is not None:
                raise RuntimeError("tell() is required before another ask().")
            if self._completed >= self.total_steps:
                return ()
            if self._worker is None:
                self._worker = Thread(target=self._run_worker, name=type(self).__name__, daemon=True)
                self._worker.start()
            self._condition.wait_for(lambda: self._request is not None or self._done or self._closed)
            self._raise_worker_error()
            if self._closed:
                return ()
            if self._request is None:
                raise RuntimeError("RL backend produced no proposal.")
            self._pending = self.context.search_space.from_genotype(
                self._request,
                metadata={"algorithm": {"name": type(self).__name__, "step": self._completed + 1}},
            )
            self._request = None
            return (deepcopy(self._pending),)

    def tell(self, batch: EvaluatedBatch) -> None:
        with self._condition:
            self._raise_worker_error()
            if self._pending is None or self._closed:
                raise RuntimeError("tell() requires a pending proposal.")
            if not isinstance(batch, EvaluatedBatch) or len(batch) != 1:
                raise ValueError("tell() requires exactly one EvaluatedBatch item.")
            if batch.objective_names != self.context.objective_schema.names:
                raise ValueError("Batch objective schema does not match the configured schema.")
            item = batch[0]
            if item.individual != self._pending or item.evaluation.result.individual_id != self._pending.id:
                raise ValueError("Evaluation does not match the pending proposal and ID.")
            values = item.objective_values
            if item.valid:
                assert values is not None
                if self._multiobjective:
                    vector = tuple(values.maximize)
                    reward = np.asarray(vector, dtype=np.float64)
                else:
                    if values.aggregate_score is None:
                        raise ValueError("PPO requires an aggregate scalar score.")
                    reward = float(values.aggregate_score)
                    vector = (reward,)
                if not np.all(np.isfinite(reward)) or np.any(np.abs(reward) > float(np.finfo(np.float32).max)):
                    raise ValueError("Reward must be finite and representable as float32.")
                if self._multiobjective:
                    reward = reward.astype(np.float32)
            else:
                reward = (np.full(len(batch.objective_names), self.failure_penalty, dtype=np.float32)
                          if self._multiobjective else self.failure_penalty)
            # Validation above is transactional: a bad tell can be retried.
            if item.valid:
                if not any(all(a >= b for a, b in zip(old, vector)) for _, old in self._best):
                    self._best = [(individual, old) for individual, old in self._best
                                  if not all(a >= b for a, b in zip(vector, old))]
                    self._best.append((self._pending, vector))
            self._completed += 1
            self._pending = None
            self._response = reward
            self._condition.notify_all()
            final = self._completed == self.total_steps
        if final:
            self._worker.join(self.shutdown_timeout)
            if self._worker.is_alive():
                self.close()
                raise RuntimeError("RL backend did not stop after the final reward.")
            self._raise_worker_error()

    def should_stop(self):
        with self._condition:
            self._raise_worker_error()
            return self._closed or self._completed >= self.total_steps

    def best_individuals(self):
        return tuple(deepcopy(individual) for individual, _ in self._best)

    def close(self):
        """Cancel blocked environment steps and join the cooperative worker.

        Arbitrary native backend computation cannot be forcibly interrupted by
        Python threads; a non-cooperative backend raises after shutdown_timeout.
        """
        with self._condition:
            self._closed = True
            self._pending = None
            self._condition.notify_all()
        if self._worker is not None:
            self._worker.join(self.shutdown_timeout)
            if self._worker.is_alive():
                raise RuntimeError("RL backend did not stop within shutdown_timeout.")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
