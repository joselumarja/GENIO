"""Run insect F1 versus HLS hardware utilization genetic search.

Run ``python -m use_cases.insect_segmentation.run_genetic_search`` from the
repository root after configuring Vitis (``XILINX_VITIS`` or
``GENIO_VITIS_VERSION``), ``VITIS_LIBRARIES_PATH`` and the dataset paths
``GENIO_IMAGES_PATH`` / ``GENIO_MASKS_PATH``.

Each of FF, LUT, BRAM and DSP contributes 25% of the hardware subscore.
F1 and hardware each receive 50% of the final fitness group weighting; edit
RESOURCE_WEIGHTS in hardware_objective.py and OBJECTIVE_WEIGHTS below to tune them.
The source scenario contains system genes, but this run has no system step:
project to HLS plus pipeline with dataclasses.replace, preserving original slots.
Batch min/max ranges are fitted anew per generation for selection, whereas the
global winner uses the same weighted scalarizer on raw maximize-oriented values
so winners across generations are comparable.
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path
from random import Random


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from genio import (  # noqa: E402
    CSVStatisticsCollector,
    PopulationAnalysisCollector,
    EvaluationStep,
    EvaluationWorkflow,
    GeneticSearch,
    MetricObjective,
    MinMaxNormalizer,
    NormalizationScope,
    ObjectiveSet,
    OptimizationDirection,
    OptimizationSession,
    SearchSpace,
    WeightedMeanScalarizer,
)
from genio_use_cases.image_pipeline import (  # noqa: E402
    HLSImagePipelineComposer,
    HLSImagePipelineSynthesisTask,
    PythonImageFunctionalTask,
    PythonImagePipelineComposer,
)
from use_cases.fpga_insect_segmentation.hardware_objective import (  # noqa: E402
    HardwareUtilizationObjective,
)


SCENARIO_PATH = ROOT / "use_cases/fpga_insect_segmentation/scenarios/insect_segmentation_pipeline.json"
DEFINITIONS_PATH = ROOT / "search_space/stages/definitions"
HLS_TEMPLATES_PATH = ROOT / "use_cases/fpga_insect_segmentation/hls_templates/vitis_vision_image_pipeline"
HLS_IMPLEMENTATIONS_INCLUDE_PATH = ROOT / "use_cases/fpga_insect_segmentation/hls_templates/vitis_vision_image_pipeline/include"

DATASETS_PATH = Path(os.environ.get("DATASETS_PATH"))
IMAGES_PATH = DATASETS_PATH / "Olive_Fly_Grayscale/Images"
MASKS_PATH = DATASETS_PATH / "Olive_Fly_Grayscale/Masks"

VITIS_LIBRARIES_PATH = Path(os.environ.get("VITIS_LIBRARIES_PATH"))
VITIS_VERSION = Path(os.environ["XILINX_VITIS"]).name
OUTPUT_DIR = Path(os.environ.get("GENIO_OUTPUT_DIR", ROOT / "tmp/insect_genetic_search"))

MAX_WORKERS = int(os.environ.get("GENIO_MAX_WORKERS_FPGA_IMPL", os.cpu_count()))

OBJECTIVE_WEIGHTS = {"f1": 0.5, "hardware": 0.5}
ROWS = 3840
COLS = 2160
FPGA_PART = " xczu3eg-sbva484-1-i"
HLS_TIMEOUT_SECONDS = 45 * 60

GENERATIONS = 20
POPULATION_SIZE = 100
MUTATION_PROBABILITY = 0.05
SEED = 0


def main() -> None:
    """Evaluate pipeline and HLS genes"""

    search_space = SearchSpace(SCENARIO_PATH, DEFINITIONS_PATH)


    #SEARCH ALGORITHM

    scalarizer = WeightedMeanScalarizer(weights=OBJECTIVE_WEIGHTS)

    algorithm = GeneticSearch(
        population_size=POPULATION_SIZE,
        max_generations=GENERATIONS,
        mutation_probability=MUTATION_PROBABILITY,
        balanced_initialization=True,
        random=Random(SEED),
        global_best_scalarizer=scalarizer,
    )


    #STEPS

    functional_step = EvaluationStep(
        id="python_image_functional",
        task_class=PythonImageFunctionalTask,
        config={
            "composer": PythonImagePipelineComposer(DEFINITIONS_PATH),
            "images_path": IMAGES_PATH,
            "references_path": MASKS_PATH,
            "rows": ROWS,
            "cols": COLS,
            "metrics": ("mask_f1",),
        },
    )

    hls_step = EvaluationStep(
        id="hls_image_pipeline_synthesis",
        task_class=HLSImagePipelineSynthesisTask,
        config={
            "composer": HLSImagePipelineComposer(
                DEFINITIONS_PATH,
                templates_path=HLS_TEMPLATES_PATH,
                vitis_version=VITIS_VERSION,
                image_type="XF_8UC1",
                rows=ROWS,
                cols=COLS,
                interface="axi_stream",
            ),
            "part": FPGA_PART,
        },
        timeout_seconds=HLS_TIMEOUT_SECONDS,
    )


    #OBJECTIVES

    objective_set = ObjectiveSet(
        (
            MetricObjective(
                metric=f"{functional_step.id}.mask_f1",
                direction=OptimizationDirection.MAXIMIZE,
                name="f1",
            ),
            HardwareUtilizationObjective(hls_step.id),
        ),
        normalizer=MinMaxNormalizer(scope=NormalizationScope.BATCH),
        scalarizer=scalarizer,
    )


    #OPTIMIZATION SESSION

    session = OptimizationSession(
        id="insect_genetic_search",
        run_id="insect_genetic_search",
        search_space=search_space,
        algorithm=algorithm,
        evaluation_workflow=EvaluationWorkflow((functional_step, hls_step)),
        statistics=PopulationAnalysisCollector(OUTPUT_DIR / "statistics"),
        objective_set=objective_set,
        max_workers=MAX_WORKERS,
        work_dir=OUTPUT_DIR / "work",
        execution_metadata={
            "vitis_libraries_path": str(VITIS_LIBRARIES_PATH.resolve()),
            "hls_include_paths": [str(HLS_IMPLEMENTATIONS_INCLUDE_PATH.resolve())],
        },
        #keep_all_individuals=True,
    )

    result = session.run()


    #RESULTS

    print(f"Evaluations: {len(result.evaluations)}")
    for individual in result.best_individuals:
        print("BEST", individual.id, individual.genotype)
    print(f"CSV: {result.statistics['individuals_csv']}")
    print(f"Summary: {result.statistics['run_summary']}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Work: {OUTPUT_DIR / 'work'}")


if __name__ == "__main__":
    main()
