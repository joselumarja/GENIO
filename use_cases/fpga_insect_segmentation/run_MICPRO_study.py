"""Compare search strategies on insect F1 and HLS resource utilization.

Run from the repository root with DATASETS_PATH, XILINX_VITIS and
VITIS_LIBRARIES_PATH configured. Use --algorithms to select the strategies.
Each run gets its own output directory. The RL algorithms require optional
dependencies. PPO uses unnormalized objectives; NSGA-II and MOEA/D optimize
both objectives rather than the weighted scalar score. Q-learning uses a
factorized MultiDiscrete approximation, not the original Envelope algorithm.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from random import Random
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from genio import (  # noqa: E402
    PopulationStatisticsCollector,
    EvaluationStep,
    EvaluationWorkflow,
    GymnasiumSearch,
    MOEADSearch,
    MOGymnasiumSearch,
    NSGA2Search,
    ParticleSwarmSearch,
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
IMAGES_PATH = DATASETS_PATH / "Olive_Fly/Images"
MASKS_PATH = DATASETS_PATH / "Olive_Fly/Masks"

VITIS_LIBRARIES_PATH = Path(os.environ.get("VITIS_LIBRARIES_PATH"))
VITIS_VERSION = Path(os.environ["XILINX_VITIS"]).parent.name
OUTPUT_DIR = Path(os.environ.get("GENIO_OUTPUT_DIR", ROOT / "tmp/pipeline_experiment_MICPRO"))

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


def main(algorithms:dict) -> None:

    """Run each selected strategy with independent search and output state."""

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
                image_type="XF_8UC3",
                rows=ROWS,
                cols=COLS,
                interface="axi_video",
            ),
            "part": FPGA_PART,
        },
        timeout_seconds=HLS_TIMEOUT_SECONDS,
    )


    for name in algorithms.keys():
        run_id = f"{name}-{uuid4().hex}"
        output_dir = OUTPUT_DIR / name / run_id

        # PPO requires rewards comparable across batches; raw objectives are stable.
        if name == "ppo":
            normalizer = None
        else:
            normalizer = MinMaxNormalizer(scope=NormalizationScope.BATCH)

        objective_set = ObjectiveSet(
            (
                MetricObjective(
                    metric=f"{functional_step.id}.mask_f1",
                    direction=OptimizationDirection.MAXIMIZE,
                    name="f1",
                ),
                HardwareUtilizationObjective(hls_step.id),
            ),
            normalizer=normalizer,
            scalarizer=scalarizer,
        )
        session = OptimizationSession(
            id=f"pipeline_experiment_MICPRO_{name}",
            run_id=run_id,
            search_space=SearchSpace(SCENARIO_PATH, DEFINITIONS_PATH),
            algorithm=algorithms[name](),
            evaluation_workflow=EvaluationWorkflow((functional_step, hls_step)),
            statistics=PopulationStatisticsCollector(output_dir / "statistics"),
            objective_set=objective_set,
            max_workers=MAX_WORKERS,
            work_dir=output_dir / "work",
            execution_metadata={
                "vitis_libraries_path": str(VITIS_LIBRARIES_PATH.resolve()),
                "hls_include_paths": [str(HLS_IMPLEMENTATIONS_INCLUDE_PATH.resolve())],
            },
        )
        print(f"Algorithm: {name}", flush=True)
        result = session.run()
        print(f"Evaluations: {len(result.evaluations)}")
        for individual in result.best_individuals:
            print("BEST", individual.id, individual.genotype)
        print(f"CSV: {result.statistics['csv']['individuals_csv']}")
        print(f"Summary: {result.statistics['csv']['run_summary']}")
        print(f"Output: {output_dir}")


if __name__ == "__main__":

    scalarizer = WeightedMeanScalarizer(weights=OBJECTIVE_WEIGHTS)

    algorithms = {
            "genetic": lambda: GeneticSearch(
                population_size=POPULATION_SIZE,
                max_generations=GENERATIONS,
                mutation_probability=MUTATION_PROBABILITY,
                balanced_initialization=True,
                random=Random(SEED),
                global_best_scalarizer=scalarizer,
            ),
            "pso": lambda: ParticleSwarmSearch(
                swarm_size=POPULATION_SIZE, max_generations=GENERATIONS,
                max_evaluations=GENERATIONS*POPULATION_SIZE, w=0.7, c1=1.5, c2=1.5,
                minfunc=None, minstep=None, seed=SEED,
                global_best_scalarizer=scalarizer,
            ),
            "nsga2": lambda: NSGA2Search(
                population_size=POPULATION_SIZE, max_generations=GENERATIONS, seed=SEED,
            ),
            "moead": lambda: MOEADSearch(
                population_size=POPULATION_SIZE, max_generations=GENERATIONS,
                n_neighbors=15, prob_neighbor_mating=0.7, seed=SEED,
            ),
            "ppo": lambda: GymnasiumSearch(
                total_steps=GENERATIONS, seed=SEED,
                backend_kwargs={"n_steps": 1, "batch_size": 1, "normalize_advantage": False},
            ),
            "qlearn": lambda: MOGymnasiumSearch(
                total_steps=GENERATIONS, algorithm="FACTORIZED_ENVELOPE_Q-LEARNING", seed=SEED,
                backend_kwargs={"learning_starts": 1, "batch_size": 1},
            ),
        }
    
    main(algorithms)
