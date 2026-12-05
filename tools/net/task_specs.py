from __future__ import annotations

from dataclasses import dataclass

from gauge.core.types import (
    DETECT_CLASS_NAMES,
    GAUGE_TYPES,
    OBB_CLASS_NAMES,
    PHENOTYPE_NAMES,
    REGION_NAMES,
)

DATASET_NAMES = (
    "gauge", "digital", "thermo", "round_hygro", "circular_hygro", "digital_indicator",
)
CLI_DATASETS = (*DATASET_NAMES, "multi")
ALL_MODES = (*DATASET_NAMES, "multi")
ANALOG_MODES = ("gauge", "round_hygro", "circular_hygro")
DIGITAL_MODES = ("digital", "digital_indicator")


@dataclass(frozen=True)
class TaskSpec:
    modes: tuple[str, ...]
    source: str
    domain: str
    names: tuple[str, ...] | None = None
    kpt_shape: tuple[int, int] | None = None
    crop_margin: float = 0.02
    imgsz: int = 1280
    input_height: int | None = None
    input_width: int | None = None
    global_task: bool = False


@dataclass(frozen=True)
class TrainingJob:
    task: str
    mode: str | None
    data: str | None = None
    output_group: str | None = None


TASK_SPECS = {
    "detect": TaskSpec(
        ALL_MODES, "derived", "full", names=DETECT_CLASS_NAMES, global_task=True,
    ),
    "router": TaskSpec(
        DATASET_NAMES, "derived", "full", names=PHENOTYPE_NAMES, global_task=True,
    ),
    "region": TaskSpec(
        ANALOG_MODES, "derived", "instrument", names=REGION_NAMES,
    ),
    "obb": TaskSpec(
        ANALOG_MODES, "native", "region", names=OBB_CLASS_NAMES,
    ),
    "pose": TaskSpec(
        ANALOG_MODES, "native", "region", names=("gauge",), kpt_shape=(7, 3),
    ),
    "text": TaskSpec(
        ANALOG_MODES, "native", "region", names=("text",),
    ),
    "screen": TaskSpec(
        DIGITAL_MODES, "derived", "instrument", names=("display",), kpt_shape=(4, 3),
    ),
    "thermo_pose": TaskSpec(
        ("thermo",), "derived", "instrument", names=("thermometer",), kpt_shape=(3, 3),
    ),
    "crnn": TaskSpec(
        (*ANALOG_MODES, *DIGITAL_MODES), "native", "strip", input_height=32, input_width=128,
    ),
    "unit": TaskSpec(
        DIGITAL_MODES, "derived", "instrument",
    ),
    "range": TaskSpec(
        ("thermo",), "derived", "instrument",
    ),
}
MULTI_ROUTER_SPEC = TaskSpec(
    ("multi",), "native", "full", names=GAUGE_TYPES, global_task=True,
)


def training_jobs(task: str, dataset: str | None = None) -> list[TrainingJob]:
    if task != "all" and task not in TASK_SPECS:
        raise ValueError(f"unknown training task: {task}")
    if dataset is not None and dataset not in CLI_DATASETS:
        raise ValueError(f"unknown dataset: {dataset}")
    tasks = list(TASK_SPECS) if task == "all" else [task]
    jobs = []
    for name in tasks:
        spec = TASK_SPECS[name]
        if spec.global_task:
            if dataset == "multi" and name == "router":
                jobs.append(TrainingJob(name, "multi", output_group="multi"))
                continue
            if dataset is not None:
                if task != "all":
                    raise ValueError(f"task '{name}' is not configured for dataset '{dataset}'")
                continue
            jobs.append(TrainingJob(name, None))
            continue
        modes = spec.modes
        if dataset is not None:
            if dataset not in modes:
                if task != "all":
                    raise ValueError(f"task '{name}' is not configured for dataset '{dataset}'")
                continue
            modes = (dataset,)
        jobs.extend(TrainingJob(name, mode, output_group=mode) for mode in modes)
    return jobs
