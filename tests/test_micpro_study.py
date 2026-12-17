"""Exercise the study configuration without launching external tools."""

import importlib
import sys
from types import SimpleNamespace

import pytest
from genio import DesignDimensionSpec, SearchScenarioSpec, SearchSpace


@pytest.fixture
def study(monkeypatch, tmp_path):
    monkeypatch.setenv("DATASETS_PATH", str(tmp_path))
    monkeypatch.setenv("VITIS_LIBRARIES_PATH", str(tmp_path))
    monkeypatch.setenv("XILINX_VITIS", str(tmp_path / "2023.1" / "Vitis"))
    monkeypatch.setenv("GENIO_OUTPUT_DIR", str(tmp_path / "results"))
    name = "use_cases.fpga_insect_segmentation.run_MICPRO_study"
    sys.modules.pop(name, None)
    module = importlib.import_module(name)
    yield module
    sys.modules.pop(name, None)


def test_selected_algorithms_have_independent_sessions(study, monkeypatch, capsys):
    sessions = []

    def small_space(*_args):
        return SearchSpace.from_scenario(SearchScenarioSpec(
            id="small", domain_order=("model",),
            design_spaces={"model": {"size": DesignDimensionSpec((1, 2))}},
        ))

    def fake_run(session):
        session.algorithm.configure(session._algorithm_context)
        sessions.append(session)
        return SimpleNamespace(
            evaluations=(), best_individuals=(), statistics=session.statistics.snapshot()
        )

    monkeypatch.setattr(study.OptimizationSession, "run", fake_run)
    monkeypatch.setattr(study, "SearchSpace", small_space)
    monkeypatch.setattr(sys, "argv", [
        "study", "--algorithms", "genetic", "pso", "nsga2", "moead",
        "ppo", "qlearn",
    ])
    study.main()

    assert [type(session.algorithm).__name__ for session in sessions] == [
        "GeneticSearch", "ParticleSwarmSearch", "NSGA2Search", "MOEADSearch",
        "GymnasiumSearch", "MOGymnasiumSearch",
    ]
    assert len({session.run_id for session in sessions}) == len(sessions)
    assert len({session.work_dir for session in sessions}) == len(sessions)
    assert len({id(session.search_space) for session in sessions}) == len(sessions)
    assert all(session.statistics.csv_collector.output_dir == session.work_dir.parent / "statistics" for session in sessions)
    assert sessions[-2].objective_set.normalizer is None
    genetic, pso, nsga2, moead, ppo, qlearn = [s.algorithm for s in sessions]
    assert (genetic.population_size, genetic.max_generations, genetic.mutation_probability) == (100, 20, 0.05)
    assert (pso.swarm_size, pso.max_generations, pso.w, pso.c1, pso.c2) == (100, 20, 0.7, 1.5, 1.5)
    assert (nsga2.population_size, nsga2.max_generations) == (100, 20)
    assert (moead.population_size, moead.max_generations, moead.n_neighbors, moead.prob_neighbor_mating) == (100, 20, 15, 0.7)
    assert ppo.total_steps == qlearn.total_steps == 20
    assert qlearn.algorithm == "FACTORIZED_ENVELOPE_Q-LEARNING"
    assert ppo.backend_kwargs == {
        "n_steps": 1, "batch_size": 1, "normalize_advantage": False,
    }
    assert qlearn.backend_kwargs == {"learning_starts": 1, "batch_size": 1}
    assert capsys.readouterr().out.count("individuals.csv") == len(sessions)


def test_default_configures_qlearn_for_full_scenario(study, monkeypatch):
    sessions = []

    def fake_run(session):
        session.algorithm.configure(session._algorithm_context)
        sessions.append(session)
        return SimpleNamespace(
            evaluations=(), best_individuals=(), statistics=session.statistics.snapshot()
        )

    monkeypatch.setattr(study.OptimizationSession, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["study"])
    study.main()
    assert len(sessions) == 6
    assert sessions[-1].algorithm.algorithm == "FACTORIZED_ENVELOPE_Q-LEARNING"
    assert sessions[-1].search_space.search_space_size > 4096
