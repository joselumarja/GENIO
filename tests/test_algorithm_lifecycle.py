"""Sessions release algorithm resources on both normal and exceptional exits."""

import os
import subprocess
import sys
from unittest.mock import Mock

import pytest

from genio import (
    DesignDimensionSpec,
    EvaluationWorkflow,
    OptimizationSession,
    RandomSearch,
    SearchScenarioSpec,
    SearchSpace,
)


@pytest.mark.parametrize("fail", [False, True])
def test_session_closes_algorithm_on_exit(tmp_path, monkeypatch, fail):
    space = SearchSpace.from_scenario(SearchScenarioSpec(
        id="lifecycle", domain_order=("model",),
        design_spaces={"model": {"size": DesignDimensionSpec((1, 2))}},
    ))
    algorithm = RandomSearch(max_evaluations=1 if fail else 0)
    close = Mock()
    monkeypatch.setattr(algorithm, "close", close)
    if fail:
        monkeypatch.setattr(algorithm, "ask", Mock(side_effect=RuntimeError("training failed")))
    session = OptimizationSession(
        search_space=space, algorithm=algorithm, evaluation_workflow=EvaluationWorkflow(()),
        work_dir=tmp_path, show_progress=False,
    )
    if fail:
        with pytest.raises(RuntimeError, match="training failed"):
            session.run()
    else:
        assert session.run().evaluations == ()
    close.assert_called_once_with()


def test_new_algorithms_are_exported_without_optional_rl_imports():
    code = """
import importlib.abc
import sys

class BlockRLImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'gymnasium', 'stable_baselines3', 'mo_gymnasium', 'morl_baselines', 'torch'}:
            raise ModuleNotFoundError(fullname)

sys.meta_path.insert(0, BlockRLImports())
import genio
import genio.algorithm
for name in ('GymnasiumSearch', 'MOGymnasiumSearch', 'MOEADSearch', 'ParticleSwarmSearch'):
    assert getattr(genio, name) is getattr(genio.algorithm, name)
    assert name in genio.__all__
    assert name in genio.algorithm.__all__
"""
    subprocess.run(
        (sys.executable, "-c", code), env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True, text=True, check=True,
    )
