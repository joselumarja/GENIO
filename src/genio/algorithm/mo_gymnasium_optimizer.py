"""Optional MORL-Baselines adapters using one external evaluation per step."""

from numbers import Integral, Real
from math import isfinite

import numpy as np

from genio.algorithm._gymnasium_bridge import _RLSearch


class MOGymnasiumSearch(_RLSearch):
    """PCN, upstream Envelope, factorized Envelope, or GPI-PD.

    Rewards are the schema's raw maximizing vector, not scalarized/normalized.
    best_individuals() is the non-dominated successful archive, for any objective
    count. PCN, upstream Envelope and GPI-PD use mixed-radix Discrete actions and their outputs scale
    with the product of domain sizes, limited by max_discrete_actions.

    FACTORIZED_ENVELOPE_Q-LEARNING uses MultiDiscrete and a preference-conditioned
    neural network with one vector-Q branch per gene and uniform replay. Its joint
    Q is the mean of selected branches, so interactions are approximated. As all
    transitions terminate, Envelope's target is exactly the immediate reward;
    no next-state envelope maximization or target network affects the update.
    It is not equivalent to upstream Envelope on general environments. Output size
    is proportional to sum(domain sizes) * objectives; replay stores full actions.
    This variant requires PyTorch and accepts only the documented defaults in
    its implementation as backend_kwargs; train_kwargs must be empty.

    PCN's automatic saves/evaluations are disabled. GPI-PD preserves its GPI-LS
    outer loop: policy evaluations used to select weights also go through ask/
    tell and count against total_steps. The budget may interrupt an LS cycle.
    Model-based Dyna is disabled because upstream ModelEnv only supports named
    benchmark environments, not this one-step bandit. No checkpointing.
    Recommended API: morl-baselines==1.2.0, gymnasium>=1.0,<2, numpy>=1.24,<2
    (PCN 1.2.0 uses ndarray.ptp). PyTorch is a transitive optional dependency.
    """

    _multiobjective = True

    def __init__(self, *, total_steps, algorithm="PCN", max_discrete_actions=4096, seed=0, failure_penalty=-1e6, backend_kwargs=None, train_kwargs=None, shutdown_timeout=30.0):
        
        if algorithm not in ("PCN", "ENVELOPE_Q-LEARNING", "FACTORIZED_ENVELOPE_Q-LEARNING", "GPIPD"):
            raise ValueError("Unknown MORL algorithm.")
        
        if (isinstance(max_discrete_actions, bool) or not isinstance(max_discrete_actions, Integral) or not 1 <= max_discrete_actions <= np.iinfo(np.int64).max):
            raise ValueError("max_discrete_actions must be a positive int64 integer.")
        
        self.algorithm = algorithm
        self._factorized_actions = algorithm == "FACTORIZED_ENVELOPE_Q-LEARNING"
        self.max_discrete_actions = int(max_discrete_actions)
        self.train_kwargs = dict(train_kwargs or {})

        if {"total_timesteps", "eval_env", "checkpoints"} & self.train_kwargs.keys():
            raise ValueError("total_timesteps, eval_env and checkpoints are controlled by the adapter.")
        
        super().__init__(total_steps=total_steps, seed=seed, failure_penalty=failure_penalty, backend_kwargs=backend_kwargs, shutdown_timeout=shutdown_timeout)

        if self._factorized_actions:
            allowed = {"learning_rate", "initial_epsilon", "buffer_size", "batch_size", "learning_starts", "gradient_updates", "num_sample_w", "net_arch"}

            if self.train_kwargs or set(self.backend_kwargs) - allowed:
                raise ValueError("Unsupported factorized Envelope option or non-empty train_kwargs.")
            
            for name, default in (("learning_rate", 3e-4), ("initial_epsilon", 0.01)):
                value = self.backend_kwargs.get(name, default)

                if (isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or not (value > 0 if name == "learning_rate" else 0 <= value <= 1)):
                    raise ValueError(f"Invalid factorized Envelope {name}.")
                
            for name, default in (("buffer_size", 10000), ("batch_size", 256), ("learning_starts", 100), ("gradient_updates", 1), ("num_sample_w", 4)):
                value = self.backend_kwargs.get(name, default)

                if isinstance(value, bool) or not isinstance(value, Integral) or value < (0 if name == "learning_starts" else 1):
                    raise ValueError(f"Invalid factorized Envelope {name}.")
                
            arch = self.backend_kwargs.get("net_arch", (256, 256))

            if not isinstance(arch, (tuple, list)) or any(isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in arch):
                raise ValueError("Invalid factorized Envelope net_arch.")

    def configure(self, context):

        if not self._factorized_actions and context.search_space.search_space_size > self.max_discrete_actions:
            raise ValueError("Discrete action product exceeds max_discrete_actions; use PPO or a smaller space.")
        
        super().configure(context)

    def _train(self, env):
        if self._factorized_actions:
            try:
                import torch
                from torch import nn
            except ImportError as exc:
                raise ImportError("Factorized Envelope requires optional dependency PyTorch.") from exc
            rng = np.random.default_rng(self.seed)
            options = {"learning_rate": 3e-4, "initial_epsilon": 0.01, "buffer_size": min(10000, self.total_steps),
                       "batch_size": 256, "learning_starts": 100, "gradient_updates": 1,
                       "num_sample_w": 4, "net_arch": (256, 256), **self.backend_kwargs}
            lengths = tuple(int(n) for n in env.action_space.nvec)
            # Use a private RNG for initialization without changing PyTorch's global state.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.seed)
                layers = []
                width = env.reward_dim + 1
                for hidden in options["net_arch"]:
                    layers.extend((nn.Linear(width, hidden), nn.ReLU()))
                    width = hidden
                layers.append(nn.Linear(width, sum(lengths) * env.reward_dim))
                network = nn.Sequential(*layers)
            optimizer = torch.optim.Adam(network.parameters(), lr=options["learning_rate"])
            capacity = min(options["buffer_size"], self.total_steps)
            actions = np.empty((capacity, len(lengths)), dtype=np.int64)
            rewards = np.empty((capacity, env.reward_dim), dtype=np.float32)
            offsets = np.cumsum((0,) + lengths[:-1])
            obs, _ = env.reset(seed=self.seed)
            for step in range(self.total_steps):
                preference = rng.dirichlet(np.ones(env.reward_dim))
                if step < options["learning_starts"] or rng.random() < options["initial_epsilon"]:
                    action = np.asarray([rng.integers(n) for n in lengths], dtype=np.int64)
                else:
                    with torch.no_grad():
                        inp = torch.tensor(np.concatenate((obs, preference)), dtype=torch.float32)
                        q = network(inp).reshape(sum(lengths), env.reward_dim)
                        scores = q @ torch.tensor(preference, dtype=torch.float32)
                        action = np.asarray([int(scores[start:start+n].argmax()) for start, n in zip(offsets, lengths)], dtype=np.int64)
                _, reward, terminated, truncated, _ = env.step(action)
                if not terminated or truncated:
                    raise RuntimeError("Factorized Envelope requires terminal one-step transitions.")
                actions[step % capacity] = action
                rewards[step % capacity] = reward
                if step + 1 >= options["learning_starts"]:
                    for _ in range(options["gradient_updates"]):
                        indices = rng.integers(min(step + 1, capacity), size=options["batch_size"])
                        indices = np.tile(indices, options["num_sample_w"])
                        weights = np.repeat(rng.dirichlet(np.ones(env.reward_dim), size=options["num_sample_w"]), options["batch_size"], axis=0)
                        inputs = torch.tensor(np.column_stack((np.zeros(len(indices)), weights)), dtype=torch.float32)
                        q = network(inputs).reshape(len(indices), sum(lengths), env.reward_dim)
                        selected = torch.as_tensor(actions[indices] + offsets, dtype=torch.long)
                        prediction = q[torch.arange(len(indices))[:, None], selected].mean(dim=1)
                        # The Envelope bootstrap is multiplied by zero for terminal transitions.
                        target = torch.as_tensor(rewards[indices])
                        loss = nn.functional.mse_loss(prediction, target)
                        optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(network.parameters(), 1.0)
                        optimizer.step()
                obs, _ = env.reset()
            return
        try:
            if self.algorithm == "PCN":
                from morl_baselines.multi_policy.pcn.pcn import PCN

                class ExternalPCN(PCN):
                    def save(self, *args, **kwargs):
                        pass

                    def evaluate(self, *args, **kwargs):
                        # Upstream calls this even with log=False. Its outputs
                        # are unused without logging; do not evaluate policies.
                        return (), (), ()

                kwargs = {"scaling_factor": np.ones(env.reward_dim + 1, dtype=np.float32),
                          "device": "cpu", **self.backend_kwargs}
                model = ExternalPCN(env=env, log=False, seed=self.seed, **kwargs)
                train_kwargs = {"ref_point": np.zeros(env.reward_dim, dtype=np.float32),
                                "num_er_episodes": min(20, self.total_steps), "num_step_episodes": 1,
                                **self.train_kwargs}
                model.train(total_timesteps=self.total_steps, eval_env=None, **train_kwargs)
            else:
                kwargs = {"buffer_size": min(10000, self.total_steps), "device": "cpu"}
                if self.algorithm == "ENVELOPE_Q-LEARNING":
                    from morl_baselines.multi_policy.envelope.envelope import Envelope
                    backend = Envelope
                else:
                    from morl_baselines.multi_policy.gpi_pd.gpi_pd import GPIPD
                    backend = GPIPD
                    kwargs["dyna"] = False
                kwargs.update(self.backend_kwargs)
                if self.algorithm == "GPIPD" and kwargs["dyna"]:
                    raise ValueError("GPI-PD dyna=True is unsupported for the external one-step environment.")
                model = backend(env=env, log=False, seed=self.seed, **kwargs)
                model.replay_buffer.actions = model.replay_buffer.actions.astype(np.int64)
                if self.algorithm == "ENVELOPE_Q-LEARNING":
                    model.train(total_timesteps=self.total_steps, eval_env=None, **self.train_kwargs)
                else:
                    train_kwargs = {"ref_point": np.zeros(env.reward_dim, dtype=np.float32),
                                    "timesteps_per_iter": min(1000, self.total_steps),
                                    "num_eval_episodes_for_front": 1, **self.train_kwargs}
                    model.train(total_timesteps=self.total_steps, eval_env=env,
                                checkpoints=False, **train_kwargs)
        except ImportError as exc:
            raise ImportError("MOGymnasiumSearch requires optional dependency morl-baselines and its RL dependencies.") from exc


__all__ = ["MOGymnasiumSearch"]
