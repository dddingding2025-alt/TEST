from __future__ import annotations

from pathlib import Path

import numpy as np

from .dataset import list_subjects, load_subject
from .labels import ID_TO_STAGE


def summarize_processed(processed_dir: str | Path, pattern: str = "*.npz") -> dict:
    paths = list_subjects(processed_dir, pattern)
    counts = np.zeros(5, dtype=np.int64)
    subject_epochs = {}
    sample_rates = set()
    for path in paths:
        record = load_subject(path)
        subject_epochs[record.subject_id] = int(len(record.y))
        sample_rates.add(record.sample_rate)
        counts += np.bincount(record.y, minlength=5)
    return {
        "n_subjects": len(paths),
        "sample_rates": sorted(sample_rates),
        "stage_counts": {ID_TO_STAGE[i]: int(counts[i]) for i in range(5)},
        "subject_epochs": subject_epochs,
    }
