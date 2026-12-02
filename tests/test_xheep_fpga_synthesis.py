"""FPGA synthesis command and Vivado utilization handling."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from genio.core.individual import Individual
from genio.evaluation.task import TaskContext
from genio_use_cases.xheep import XHeepFPGASynthesisResultError, XHeepFPGASynthesisTask
from genio_use_cases.xheep.gr_heep import GRHeepConfigurationComposer
from genio_use_cases.xheep.xheep_verilator_simulation import (
    XHeepVerilatorSimulationConfigurationError,
    _XHeepRunResult,
)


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


@pytest.fixture
def vivado_root(tmp_path, monkeypatch):
    root = tmp_path / "Xilinx/2025.2/Vivado"
    root.mkdir(parents=True)
    (root / "settings64.sh").write_text("# Vivado settings\n")
    monkeypatch.setenv("XILINX_VIVADO", str(root))
    monkeypatch.delenv("VIVADO_ROOT", raising=False)
    return root


def test_docker_commands_use_selected_board(tmp_path, docker_user, vivado_root):
    task = make_task(tmp_path, docker_image="example/image:1", fpga_board="zcu104", conda_tool="")
    command = task._command(task.commands[1], tmp_path, "container")
    assert command[:3] == ("docker", "run", "--rm")
    assert "FPGA_BOARD=zcu104" in command
    assert ".SHELLFLAGS=-o pipefail -c" in command
    generation = task._command(task.commands[0], tmp_path, "container")
    assert generation[:3] == ("docker", "run", "--rm")
    assert "TARGET=zcu104" in generation
    for wrapped in (generation, command):
        assert f"VIVADO_ROOT={vivado_root}" in wrapped
        installation = vivado_root.parent.parent
        assert f"{installation}:{installation}:ro" in wrapped
        assert f"{tmp_path}:/workspace/x-heep" in wrapped
        assert "1234:5678" in wrapped


@pytest.mark.parametrize("layout", ["Xilinx/2025.2/Vivado", "AMD/Vivado/2025.2", "custom/vivado"])
def test_vivado_installation_layouts(tmp_path, layout):
    root = tmp_path / layout
    root.mkdir(parents=True)
    (root / "settings64.sh").touch()
    task = make_task(tmp_path, vivado_root=root)
    expected = root if layout == "custom/vivado" else root.parent.parent
    assert task._vivado_paths() == (root, expected)


def test_vivado_environment_and_explicit_override(tmp_path, monkeypatch, vivado_root):
    monkeypatch.setenv("VIVADO_ROOT", str(vivado_root))
    monkeypatch.setenv("XILINX_VIVADO", "/missing")
    assert make_task(tmp_path)._vivado_paths()[0] == vivado_root
    monkeypatch.setenv("VIVADO_ROOT", "/missing")
    assert make_task(tmp_path, vivado_root=vivado_root)._vivado_paths()[0] == vivado_root


@pytest.mark.parametrize("root", [None, "relative/Vivado", "/missing/Vivado"])
def test_invalid_vivado_root(tmp_path, monkeypatch, root):
    monkeypatch.delenv("VIVADO_ROOT", raising=False)
    monkeypatch.delenv("XILINX_VIVADO", raising=False)
    with pytest.raises(XHeepVerilatorSimulationConfigurationError, match="Vivado|vivado_root"):
        make_task(tmp_path, vivado_root=root)._vivado_paths()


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
def test_docker_flow_order_and_failure(tmp_path, monkeypatch, generation_returncode, docker_user, vivado_root):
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
        assert command[:2] == ("docker", "run")
        assert "container_name" in task.runtime_state
        metadata = json.loads((tmp_path / "artifacts/xheep_run_metadata.json").read_text())
        assert metadata["container_name"] == task.runtime_state["container_name"]
        assert "vivado-fpga" in command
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
        assert calls[0][calls[0].index("--name") + 1] != calls[1][calls[1].index("--name") + 1]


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


@pytest.mark.slow
@pytest.mark.skipif(
    not (os.environ.get("GENIO_TEST_XHEEP_DOCKER_IMAGE") and os.environ.get("XILINX_VIVADO")),
    reason="Set GENIO_TEST_XHEEP_DOCKER_IMAGE and XILINX_VIVADO for real Docker FPGA synthesis",
)
def test_real_docker_fpga_flow(tmp_path):
    checkout = tmp_path / "checkout with spaces"
    checkout.mkdir()
    (checkout / "input.sv").write_text(
        "module smoke(input clk, output reg [3:0] count);\n"
        "always @(posedge clk) count <= count + 1'b1;\n"
        "endmodule\n"
    )
    (checkout / "Makefile").write_text(
        "mcu-gen:\n"
        "\tverible-verilog-format --version\n"
        "\tfusesoc --version\n"
        "\tcp input.sv generated.sv\n"
        "vivado-fpga:\n"
        "\ttest -f generated.sv\n"
        "\tvivado -notrace -mode batch -source smoke.tcl\n"
    )
    (checkout / "smoke.tcl").write_text(
        "read_verilog -sv generated.sv\n"
        "synth_design -top smoke -part xc7a100tcsg324-1\n"
        "file mkdir build/synth_1\n"
        "report_utilization -file build/synth_1/smoke_utilization_synth.rpt\n"
        "create_clock -period 20 [get_ports clk]\n"
        "opt_design\nplace_design\nroute_design\n"
        "report_timing_summary -file build/timing.rpt\n"
    )
    task = make_task(
        tmp_path, docker_image=os.environ["GENIO_TEST_XHEEP_DOCKER_IMAGE"],
        vivado_root=Path(os.environ["XILINX_VIVADO"]), conda_tool="not-used",
    )
    result = task._run_commands(TaskContext(tmp_path), checkout)
    metadata = json.loads((tmp_path / "artifacts/xheep_run_metadata.json").read_text())
    assert metadata["status"] == "success"
    assert all(command[:2] == ["docker", "run"] for command in metadata["commands"])
    reports = list((checkout / "build").rglob("synth_1/*_utilization_synth.rpt"))
    assert len(reports) == 1
    values = task._parse_utilization(reports[0].read_text())
    assert values["ff"] == 4
    assert values["available_lut"] == 63400
    assert (checkout / "build/timing.rpt").is_file()
    assert reports[0].stat().st_uid == os.getuid()
    assert len(result.log_paths) == 4
