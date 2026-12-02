"""Validate the date experiment's assembled FPGA workflow."""

from types import SimpleNamespace
import importlib.util
from pathlib import Path

from genio_use_cases.xheep import XHeepFPGASynthesisTask

spec = importlib.util.spec_from_file_location(
    "date_experiments_run", Path(__file__).resolve().parents[1] / "use_cases/date_experiments/run.py"
)
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def test_vitis_version_installation_layouts(monkeypatch):
    monkeypatch.delenv("GENIO_VITIS_VERSION", raising=False)
    monkeypatch.setenv("XILINX_VITIS", "/opt/Xilinx/2025.2/Vitis")
    assert run.vitis_version() == "2025.2"
    monkeypatch.setenv("XILINX_VITIS", "/opt/Xilinx/Vitis/2023.1")
    assert run.vitis_version() == "2023.1"
    monkeypatch.setenv("GENIO_VITIS_VERSION", "2024.1")
    assert run.vitis_version() == "2024.1"


def test_date_experiment_includes_fpga_objectives(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setenv("GENIO_VITIS_VERSION", "2024.1")
    monkeypatch.setenv("GENIO_OUTPUT_DIR", str(tmp_path))
    monkeypatch.delenv("GENIO_XHEEP_FPGA_DOCKER_IMAGE", raising=False)
    monkeypatch.setattr(run, "first_input_image", lambda path: tmp_path / "image.png")

    class FakeSession:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def run(self):
            return SimpleNamespace(
                statistics={
                    "csv": {"individuals_csv": "results.csv"},
                    "analysis": {"analysis_summary": "summary", "analysis_manifest": "manifest",
                                 "generated_plots": []},
                },
                evaluations=[], best_individuals=[],
            )

    monkeypatch.setattr(run, "OptimizationSession", FakeSession)
    run.main("genio_trans_mem_mem")

    steps = captured["evaluation_workflow"].execution_order()
    fpga = steps[-1]
    assert fpga.task_class is XHeepFPGASynthesisTask
    assert fpga.config["fpga_board"] == "nexys-a7-100t"
    assert fpga.config["composer"] is steps[-2].config["composer"]
    assert steps[-2].config["docker_image"] == run.XHEEP_DOCKER_IMAGE
    assert fpga.config["docker_image"] == "ghcr.io/x-heep/x-heep/x-heep-toolchain:test"
    assert "conda_environment" not in fpga.config
    assert "hls_image_pipeline_synthesis.rtl_hls_synthesis" in fpga.required_artifacts
    objectives = {objective.metric for objective in captured["objective_set"].objectives}
    assert {
        f"xheep_fpga_synthesis.xheep_fpga_synthesis.{resource}"
        for resource in ("lut", "ff", "bram_18k", "dsp")
    } <= objectives
