from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .labels import ID_TO_STAGE


def load_predictions(result_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    paths = sorted(Path(result_dir).glob("fold_*_predictions.npz"))
    if not paths:
        raise FileNotFoundError(f"No prediction files found in {result_dir}")
    y_true, y_pred, transition_true = [], [], []
    for path in paths:
        data = np.load(path)
        y_true.append(data["y_true"])
        y_pred.append(data["y_pred"])
        transition_true.append(data["transition_true"])
    return np.concatenate(y_true), np.concatenate(y_pred), np.concatenate(transition_true)


def transition_error_report(y_true: np.ndarray, y_pred: np.ndarray, transition_true: np.ndarray) -> dict:
    is_error = y_true != y_pred
    report = {
        "overall_error": float(is_error.mean()),
        "transition_error": float(is_error[transition_true == 1].mean()) if np.any(transition_true == 1) else None,
        "stable_error": float(is_error[transition_true == 0].mean()) if np.any(transition_true == 0) else None,
    }
    n1_mask = y_true == 1
    report["n1_error"] = float(is_error[n1_mask].mean()) if np.any(n1_mask) else None
    report["n1_transition_error"] = (
        float(is_error[n1_mask & (transition_true == 1)].mean()) if np.any(n1_mask & (transition_true == 1)) else None
    )
    report["n1_confusions"] = {
        ID_TO_STAGE[i]: int(np.sum(n1_mask & (y_pred == i))) for i in range(5)
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    report = transition_error_report(*load_predictions(args.result_dir))
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
