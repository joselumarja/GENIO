"""Optional Stable Baselines3 PPO adapter with external GENIO evaluation."""

from genio.algorithm._gymnasium_bridge import _RLSearch


class GymnasiumSearch(_RLSearch):
    """Optimize categorical genotypes with PPO's MultiDiscrete policy.

    Public constructor: ``total_steps``, ``seed=0``, ``failure_penalty=-1e6``,
    ``backend_kwargs=None`` and ``shutdown_timeout=30`` (keyword-only).
    Configure with a scalarizer and no normalization or fixed normalization.
    Each ask returns one individual; tell sends its aggregate maximizing score
    to PPO. Invalid/failed evaluations receive the finite penalty, never best.

    Use close() or a context manager if stopping the session early. Checkpoints
    are deliberately unsupported. Partial final rollouts are interrupted before
    an extra evaluation; they may not produce a final PPO gradient update.
    Recommended: stable-baselines3 >=2.4,<3 and gymnasium >=1.0,<2.
    """

    def _train(self, env):
        try:
            from stable_baselines3 import PPO
        except ImportError as exc:
            raise ImportError("GymnasiumSearch requires optional dependency stable-baselines3.") from exc
        kwargs = {"n_steps": 64, "batch_size": 64, "verbose": 0, "device": "cpu",
                  **self.backend_kwargs}
        model = PPO("MlpPolicy", env, seed=self.seed, **kwargs)
        model.learn(total_timesteps=self.total_steps)


__all__ = ["GymnasiumSearch"]
