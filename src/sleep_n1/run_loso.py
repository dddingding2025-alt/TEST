from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .dataset import list_subjects
from .train import train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--folds", default="all", help="'all' or comma-separated fold indexes, e.g. 0,1,2")
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    if args.max_subjects is not None:
        base_cfg["dataset"]["max_subjects"] = args.max_subjects
    if args.epochs is not None:
        base_cfg["training"]["epochs"] = args.epochs
    if args.device is not None:
        base_cfg["training"]["device"] = args.device

    paths = list_subjects(
        base_cfg["dataset"]["processed_dir"],
        base_cfg["dataset"]["subject_glob"],
        base_cfg["dataset"].get("max_subjects"),
    )
    if args.folds == "all":
        folds = list(range(len(paths)))
    else:
        folds = [int(item) for item in args.folds.split(",") if item.strip()]

    for fold in folds:
        cfg = load_config(args.config)
        cfg["dataset"].update(base_cfg["dataset"])
        cfg["training"].update(base_cfg["training"])
        cfg["split"]["fold"] = fold
        print(f"running fold {fold}/{len(paths) - 1}")
        metrics = train(cfg)
        print(
            f"fold={fold} accuracy={metrics['accuracy']:.4f} "
            f"macro_f1={metrics['macro_f1']:.4f} n1_f1={metrics['n1_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
