"""FPGA synthesis command and Vivado utilization handling."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from genio.core.individual import Individual
from genio.evaluation.task import TaskContext
from genio_use_cases.xheep import XHeepFPGASynthesisResultError, XHeepFPGASynthesisTask
from genio_use_cases.xheep.gr_heep import GRHeepConfigurationComposer
from genio_use_cases.xheep.xheep_verilator_simulation import _XHeepRunResult


REPORT = """
| Site Type       | Used  | Fixed | Available | Util% |
| Slice LUTs      | 1,234 | 0     | 63,400    | 1.95  |
| Slice Registers | 2,345 | 0     | 126,800   | 1.85  |
| Block RAM Tile  | 12.5  | 0     | 135       | 9.26  |
| DSPs            | 8     | 0     | 240       | 3.33  |
"""


def make_task(tmp_path, **kwargs):
    return XHeepFPGASynthesisTask(
        individual=Individual("candidate", "test"),
        composer=GRHeepConfigurationComposer(tmp_path, application_name="test"),
        **kwargs,
    )


@pytest.mark.parametrize("prohibited", [False, True])
def test_vivado_report_resources(prohibited):
    report = REPORT
    if prohibited:
        report = report.replace("| Available", "| Prohibited | Available")
        report = report.replace("| 0     |", "| 0     | 17         |")
        report = report.replace("Slice LUTs ", "Slice LUTs*")
    values = XHeepFPGASynthesisTask._parse_utilization(report)
    assert values == {
        "lut": 1234, "available_lut": 63400, "ff": 2345, "available_ff": 126800,
        "bram": 25, "bram_18k": 25, "available_bram": 270,
        "available_bram_18k": 270, "dsp": 8, "available_dsp": 240,
    }


def test_incomplete_report_fails():
    with pytest.raises(XHeepFPGASynthesisResultError, match="dsp"):
        XHeepFPGASynthesisTask._parse_utilization(REPORT.replace("| DSPs", "| Other"))


def test_report_without_available_column_fails():
    with pytest.raises(XHeepFPGASynthesisResultError, match="missing resources"):
        XHeepFPGASynthesisTask._parse_utilization(REPORT.replace("Available", "Prohibited"))


@pytest.fixture
def docker_user(monkeypatch):
    monkeypatch.setattr(XHeepFPGASynthesisTask, "_docker_user", lambda self: "1234:5678")


def test_mixed_commands_use_selected_board(tmp_path, docker_user):
    task = make_task(tmp_path, docker_image="example/image:1", fpga_board="zcu104")
    command = task._command(task.commands[1], tmp_path, "container")
    assert command[:5] == ("conda", "run", "--no-capture-output", "-n", "core-v-mini-mcu")
    assert "FPGA_BOARD=zcu104" in command
    assert ".SHELLFLAGS=-o pipefail -c" in command
    generation = task._command(task.commands[0], tmp_path, "container")
    assert generation[:3] == ("docker", "run", "--rm")
    assert "TARGET=zcu104" in generation


def test_conda_commands_use_selected_board(tmp_path):
    task = make_task(tmp_path, conda_environment="core-v-mini-mcu", fpga_board="nexys-a7-100t")
    prefix = ("conda", "run", "--no-capture-output", "-n", "core-v-mini-mcu")
    assert task._command(task.commands[0]) == (
        *prefix, "make", "mcu-gen", "TARGET=nexys-a7-100t",
    )
    assert task._command(task.commands[1]) == (
        *prefix, "make", "vivado-fpga", "FPGA_BOARD=nexys-a7-100t",
        "SHELL=/bin/bash", ".SHELLFLAGS=-o pipefail -c",
    )


@pytest.mark.parametrize("generation_returncode", [0, 1])
def test_mixed_flow_order_and_failure(tmp_path, monkeypatch, generation_returncode, docker_user):
    task = make_task(tmp_path, docker_image="example/image:1")
    context = TaskContext(tmp_path)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert kwargs["cwd"] == tmp_path
        if len(calls) == 1:
            assert command[:2] == ("docker", "run")
            assert "container_name" in task.runtime_state
            return SimpleNamespace(returncode=generation_returncode)
        assert command[:2] == ("conda", "run")
        assert "container_name" not in task.runtime_state
        metadata = json.loads((tmp_path / "artifacts/xheep_run_metadata.json").read_text())
        assert metadata["container_name"] is None
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("genio_use_cases.xheep.xheep_verilator_simulation.subprocess.run", run)
    if generation_returncode:
        from genio_use_cases.xheep.xheep_verilator_simulation import XHeepVerilatorSimulationError

        with pytest.raises(XHeepVerilatorSimulationError):
            task._run_commands(context, tmp_path)
        assert len(calls) == 1
    else:
        result = task._run_commands(context, tmp_path)
        assert len(calls) == 2
        assert len(result.log_paths) == 4


@pytest.mark.parametrize("top_reports", [0, 1, 2])
def test_run_discards_stale_build_and_emits_metrics(tmp_path, monkeypatch, top_reports):
    task = make_task(tmp_path)
    source = tmp_path / "source"
    checkout = tmp_path / "workspace" / "xheep"
    (checkout / "build").mkdir(parents=True)
    (checkout / "build" / "old_utilization_synth.rpt").write_text(REPORT)
    monkeypatch.setattr(XHeepFPGASynthesisTask, "_validate_configuration", lambda self, context: source)
    monkeypatch.setattr(XHeepFPGASynthesisTask, "_complete_package", lambda self: None)
    monkeypatch.setattr(XHeepFPGASynthesisTask, "_copy_checkout", lambda self, context, source: checkout)
    monkeypatch.setattr(XHeepFPGASynthesisTask, "_apply_overlay", Mock())

    def run(self, context, path):
        assert not (path / "build").exists()
        for run_name in ("clk_wizard_synth_1", "mem_gen_synth_1"):
            report = path / "build" / "project.runs" / run_name / "ip_utilization_synth.rpt"
            report.parent.mkdir(parents=True)
            report.write_text("IP report must not be selected")
        for index in range(top_reports):
            report = path / "build" / f"project_{index}.runs" / "synth_1" / "top_utilization_synth.rpt"
            report.parent.mkdir(parents=True)
            report.write_text(REPORT)
        return _XHeepRunResult(path, (), "")

    monkeypatch.setattr(XHeepFPGASynthesisTask, "_run_commands", run)
    context = TaskContext(tmp_path / "workspace")
    if top_reports != 1:
        with pytest.raises(XHeepFPGASynthesisResultError, match=f"found {top_reports}"):
            task.run(context)
        return
    output = task.run(context)
    assert output.metrics["xheep_fpga_synthesis.bram_18k"] == 25
    artifact = json.loads((context.workspace / "artifacts" / "xheep_fpga_synthesis.json").read_text())
    assert artifact["report_paths"] == [
        str(checkout / "build/project_0.runs/synth_1/top_utilization_synth.rpt")
    ]
