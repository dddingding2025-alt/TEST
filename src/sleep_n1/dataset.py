from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class SubjectRecord:
    subject_id: str
    x: np.ndarray
    y: np.ndarray
    sample_rate: int


def load_subject(path: str | Path) -> SubjectRecord:
    path = Path(path)
    data = np.load(path, allow_pickle=False)
    return SubjectRecord(
        subject_id=str(data["subject_id"]),
        x=data["x"].astype(np.float32),
        y=data["y"].astype(np.int64),
        sample_rate=int(data["sample_rate"]),
    )


def list_subjects(processed_dir: str | Path, pattern: str = "*.npz", max_subjects: int | None = None) -> list[Path]:
    paths = sorted(Path(processed_dir).glob(pattern))
    if max_subjects is not None:
        paths = paths[:max_subjects]
    return paths


class ContextSleepDataset(Dataset):
    def __init__(self, records: list[SubjectRecord], context: int = 21):
        if context % 2 != 1:
            raise ValueError("context must be odd so the center epoch is well-defined")
        self.records = records
        self.context = context
        self.radius = context // 2
        self.index: list[tuple[int, int]] = []
        for record_idx, record in enumerate(records):
            for epoch_idx in range(len(record.y)):
                self.index.append((record_idx, epoch_idx))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        record_idx, epoch_idx = self.index[idx]
        record = self.records[record_idx]
        left = max(0, epoch_idx - self.radius)
        right = min(len(record.y), epoch_idx + self.radius + 1)
        window = record.x[left:right]

        pad_left = self.radius - (epoch_idx - left)
        pad_right = self.context - window.shape[0] - pad_left
        if pad_left or pad_right:
            window = np.pad(window, ((pad_left, pad_right), (0, 0)), mode="edge")

        prev_y = record.y[max(0, epoch_idx - 1)]
        next_y = record.y[min(len(record.y) - 1, epoch_idx + 1)]
        changed = int(prev_y != record.y[epoch_idx] or next_y != record.y[epoch_idx])

        return {
            "x": torch.from_numpy(window).unsqueeze(1),
            "y": torch.tensor(record.y[epoch_idx], dtype=torch.long),
            "transition": torch.tensor(changed, dtype=torch.long),
            "subject_index": torch.tensor(record_idx, dtype=torch.long),
            "epoch_index": torch.tensor(epoch_idx, dtype=torch.long),
        }


def loso_split(paths: list[Path], fold: int) -> tuple[list[Path], list[Path]]:
    if not paths:
        raise ValueError("No processed subject files found")
    fold = fold % len(paths)
    test = [paths[fold]]
    train = [path for i, path in enumerate(paths) if i != fold]
    return train, test
