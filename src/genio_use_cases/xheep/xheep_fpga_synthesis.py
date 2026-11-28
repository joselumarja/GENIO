from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping, Sequence

from genio.evaluation.task import EvaluationOutput, TaskContext
from genio_use_cases.xheep.xheep_verilator_simulation import (
    XHeepVerilatorSimulationConfigurationError,
    XHeepVerilatorSimulationTask,
    _write_json,
)


class XHeepFPGASynthesisResultError(RuntimeError):
    """A Vivado synthesis utilization report is missing or incomplete."""


@dataclass(frozen=True, slots=True)
class XHeepFPGASynthesisTask(XHeepVerilatorSimulationTask):
    """Synthesize the integrated GR-HEEP system for a Vivado FPGA board.

    MCU generation uses the configured Docker image; Vivado runs in local Conda.
    Both commands share the same checkout and generated RTL.
    Metrics describe the whole system after synthesis, not HLS estimates.
    """

    fpga_board: str = "nexys-a7-100t"
    commands: tuple[tuple[str, ...], ...] = (
        ("make", "mcu-gen", "TARGET={fpga_board}"),
        ("make", "vivado-fpga", "FPGA_BOARD={fpga_board}",
         "SHELL=/bin/bash", ".SHELLFLAGS=-o pipefail -c"),
    )

    def _validate_configuration(self, context: TaskContext) -> Path:
        if self.fpga_board not in {
            "pynq-z2", "nexys-a7-100t", "genesys2", "aup-zu3", "zcu102", "zcu104",
        }:
            raise XHeepVerilatorSimulationConfigurationError(
                f"Unsupported FPGA board: {self.fpga_board!r}."
            )
        return super(XHeepFPGASynthesisTask, self)._validate_configuration(context)

    def _command(
        self, command: Sequence[str], checkout_dir: Path | None = None,
        container_name: str | None = None,
    ) -> tuple[str, ...]:
        rendered = tuple(arg.replace("{fpga_board}", self.fpga_board) for arg in command)
        if rendered[1:2] == ("vivado-fpga",):
            return super(XHeepFPGASynthesisTask, replace(self, docker_image=None))._command(rendered)
        return super(XHeepFPGASynthesisTask, self)._command(rendered, checkout_dir, container_name)

    def run(self, context: TaskContext) -> EvaluationOutput:
        source = self._validate_configuration(context)
        package = self._complete_package()
        checkout = self._copy_checkout(context, source)
        # A source checkout can contain reports from a different candidate or board.
        build = checkout / "build"
        if build.is_symlink():
            build.unlink()
        elif build.exists():
            shutil.rmtree(build)
        self._apply_overlay(context, package, checkout)
        result = self._run_commands(context, checkout)
        # synth_1 is the top-level run; IP synthesis runs have their own reports.
        reports = sorted((checkout / "build").rglob("synth_1/*_utilization_synth.rpt"))
        if len(reports) != 1:
            raise XHeepFPGASynthesisResultError(
                f"Expected one top-level Vivado synthesis utilization report in synth_1, found {len(reports)} in {checkout / 'build'}."
            )
        report = reports[0]
        values = self._parse_utilization(report.read_text(encoding="utf-8"))
        _write_json(context.workspace / "artifacts" / "xheep_fpga_synthesis.json", {
            "origin": "vivado_synthesis", "board": self.fpga_board,
            "report_paths": [str(report)], "log_paths": [str(path) for path in result.log_paths],
            "metrics": values,
        })
        return EvaluationOutput(metrics={f"xheep_fpga_synthesis.{key}": value for key, value in values.items()})

    @staticmethod
    def _parse_utilization(report: str) -> Mapping[str, float]:
        aliases = {
            "slice luts": "lut", "clb luts": "lut",
            "slice registers": "ff", "clb registers": "ff",
            "block ram tile": "bram", "dsps": "dsp", "dsp blocks": "dsp",
            "uram": "uram",
        }
        values: dict[str, float] = {}
        columns: dict[str, int] = {}
        for line in report.splitlines():
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if cells[0].lower() == "site type":
                columns = {cell.lower(): index for index, cell in enumerate(cells)}
                continue
            if not {"used", "available"} <= columns.keys():
                continue
            name = aliases.get(re.sub(r"\s+", " ", cells[0].rstrip("*").strip().lower()))
            if name is None or name in values:
                continue
            try:
                used = float(cells[columns["used"]].replace(",", ""))
                available = float(cells[columns["available"]].replace(",", ""))
            except (ValueError, IndexError):
                continue
            # Vivado reports 36K tiles; HLS reports equivalent 18K blocks.
            if name == "bram":
                used *= 2
                available *= 2
                values["bram_18k"] = used
                values["available_bram_18k"] = available
            values[name] = used
            values[f"available_{name}"] = available
        missing = {"lut", "ff", "bram", "dsp"} - values.keys()
        if missing:
            raise XHeepFPGASynthesisResultError(
                f"Vivado utilization report is missing resources: {', '.join(sorted(missing))}."
            )
        return values


__all__ = ["XHeepFPGASynthesisResultError", "XHeepFPGASynthesisTask"]
