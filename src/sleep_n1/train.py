from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import load_config
from .dataset import ContextSleepDataset, list_subjects, load_subject, loso_split
from .losses import build_stage_loss
from .metrics import compute_metrics, save_metrics
from .model import N1SpectralTemporalNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(paths: list[Path], context: int, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    records = [load_subject(path) for path in paths]
    dataset = ContextSleepDataset(records, context=context)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=torch.cuda.is_available())


def choose_device(requested: str = "auto") -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return torch.device("cuda")
    if requested != "auto":
        raise ValueError(f"Unsupported device: {requested}")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[dict, dict[str, np.ndarray]]:
    model.eval()
    y_true = []
    y_pred = []
    transition_true = []
    subject_index = []
    epoch_index = []
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            logits = model(x)["stage_logits"]
            y_true.append(batch["y"].numpy())
            y_pred.append(logits.argmax(dim=-1).cpu().numpy())
            transition_true.append(batch["transition"].numpy())
            subject_index.append(batch["subject_index"].numpy())
            epoch_index.append(batch["epoch_index"].numpy())
    predictions = {
        "y_true": np.concatenate(y_true),
        "y_pred": np.concatenate(y_pred),
        "transition_true": np.concatenate(transition_true),
        "subject_index": np.concatenate(subject_index),
        "epoch_index": np.concatenate(epoch_index),
    }
    return compute_metrics(predictions["y_true"], predictions["y_pred"]), predictions


def train(cfg: dict) -> dict:
    set_seed(int(cfg["seed"]))
    dataset_cfg = cfg["dataset"]
    training_cfg = cfg["training"]
    paths = list_subjects(dataset_cfg["processed_dir"], dataset_cfg["subject_glob"], dataset_cfg.get("max_subjects"))
    train_paths, test_paths = loso_split(paths, int(cfg["split"].get("fold", 0)))

    train_loader = make_loader(
        train_paths,
        context=int(dataset_cfg["context"]),
        batch_size=int(training_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(training_cfg.get("num_workers", 0)),
    )
    test_loader = make_loader(
        test_paths,
        context=int(dataset_cfg["context"]),
        batch_size=int(training_cfg["batch_size"]),
        shuffle=False,
        num_workers=int(training_cfg.get("num_workers", 0)),
    )

    device = choose_device(str(training_cfg.get("device", "auto")))
    model = N1SpectralTemporalNet(**cfg["model"]).to(device)
    stage_loss = build_stage_loss(
        training_cfg["loss"],
        n1_weight=float(training_cfg.get("n1_weight", 2.0)),
        focal_gamma=float(training_cfg.get("focal_gamma", 2.0)),
    )
    transition_weight = float(training_cfg.get("transition_loss_weight", 0.0))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg["lr"]),
        weight_decay=float(training_cfg["weight_decay"]),
    )

    for epoch in range(int(training_cfg["epochs"])):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"epoch {epoch + 1}", leave=False):
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            transition = batch["transition"].to(device)
            out = model(x)
            loss = stage_loss(out["stage_logits"], y)
            if transition_weight and "transition_logits" in out:
                loss = loss + transition_weight * F.cross_entropy(out["transition_logits"], transition)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu())
        print(f"epoch={epoch + 1} loss={total_loss / max(len(train_loader), 1):.4f}")

    metrics, predictions = evaluate(model, test_loader, device)
    out_dir = Path(cfg["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fold = int(cfg["split"].get("fold", 0))
    save_metrics(metrics, out_dir / f"fold_{fold:02d}_metrics.json")
    np.savez_compressed(out_dir / f"fold_{fold:02d}_predictions.npz", **predictions)
    torch.save(model.state_dict(), out_dir / f"fold_{fold:02d}_model.pt")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.max_subjects is not None:
        cfg["dataset"]["max_subjects"] = args.max_subjects
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.fold is not None:
        cfg["split"]["fold"] = args.fold
    if args.device is not None:
        cfg["training"]["device"] = args.device
    metrics = train(cfg)
    print(metrics)


if __name__ == "__main__":
    main()
