from __future__ import annotations

from dataclasses import dataclass


STAGE_TO_ID = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "REM": 4}
ID_TO_STAGE = {value: key for key, value in STAGE_TO_ID.items()}

ANNOTATION_TO_STAGE = {
    "Sleep stage W": "W",
    "Sleep stage 1": "N1",
    "Sleep stage 2": "N2",
    "Sleep stage 3": "N3",
    "Sleep stage 4": "N3",
    "Sleep stage R": "REM",
}


@dataclass(frozen=True)
class StageInfo:
    labels: tuple[str, ...] = ("W", "N1", "N2", "N3", "REM")
    n_classes: int = 5
    n1_index: int = 1


def normalize_annotation(description: str) -> int | None:
    stage = ANNOTATION_TO_STAGE.get(description)
    if stage is None:
        return None
    return STAGE_TO_ID[stage]
