from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


SUMMARY_KEYS = ["accuracy", "macro_f1", "kappa", "n1_f1", "n1_precision", "n1_recall"]


def aggregate(result_dir: str | Path) -> dict:
    result_dir = Path(result_dir)
    metric_files = sorted(result_dir.glob("fold_*_metrics.json"))
    if not metric_files:
        raise FileNotFoundError(f"No fold metrics found in {result_dir}")
    rows = []
    for path in metric_files:
        with path.open("r", encoding="utf-8") as handle:
            metrics = json.load(handle)
        rows.append(metrics)
    summary = {"n_folds": len(rows), "fold_files": [path.name for path in metric_files]}
    for key in SUMMARY_KEYS:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        summary[key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "values": values.tolist(),
        }
    confusion = np.asarray([row["confusion"] for row in rows], dtype=np.int64).sum(axis=0)
    summary["confusion_sum"] = confusion.tolist()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    summary = aggregate(args.result_dir)
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
