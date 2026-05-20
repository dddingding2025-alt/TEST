from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .labels import normalize_annotation


def find_pairs(raw_dir: Path) -> list[tuple[Path, Path]]:
    psg_files = sorted(raw_dir.rglob("*PSG.edf"))
    pairs = []
    for psg in psg_files:
        stem = psg.name.replace("-PSG.edf", "")
        hypnograms = sorted(psg.parent.glob(f"{stem}*-Hypnogram.edf"))
        if hypnograms:
            pairs.append((psg, hypnograms[0]))
    return pairs


def convert_pair(psg_path: Path, hypnogram_path: Path, out_dir: Path, channel: str) -> Path:
    import mne

    raw = mne.io.read_raw_edf(psg_path, preload=True, verbose="ERROR")
    if channel not in raw.ch_names:
        raise ValueError(f"Channel {channel!r} not found in {psg_path.name}; available: {raw.ch_names}")
    raw.pick([channel])
    annotations = mne.read_annotations(hypnogram_path)
    raw.set_annotations(annotations, emit_warning=False)

    sample_rate = int(raw.info["sfreq"])
    epoch_samples = sample_rate * 30
    events, event_id = mne.events_from_annotations(raw, chunk_duration=30.0, verbose="ERROR")
    id_to_desc = {value: key for key, value in event_id.items()}

    xs: list[np.ndarray] = []
    ys: list[int] = []
    signal = raw.get_data()[0].astype(np.float32)
    for onset, _, event_code in events:
        label = normalize_annotation(id_to_desc[event_code])
        if label is None:
            continue
        start = int(onset)
        stop = start + epoch_samples
        if stop > signal.shape[0]:
            continue
        epoch = signal[start:stop]
        epoch = (epoch - epoch.mean()) / (epoch.std() + 1e-6)
        xs.append(epoch)
        ys.append(label)

    if not xs:
        raise ValueError(f"No valid sleep stage epochs found for {psg_path.name}")

    subject_id = psg_path.name.replace("-PSG.edf", "")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{subject_id}.npz"
    np.savez_compressed(
        out_path,
        subject_id=subject_id,
        x=np.stack(xs).astype(np.float32),
        y=np.asarray(ys, dtype=np.int64),
        sample_rate=sample_rate,
        channel=channel,
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--channel", default="Fpz-Cz")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    pairs = find_pairs(raw_dir)
    if not pairs:
        raise SystemExit(f"No PSG/Hypnogram EDF pairs found under {raw_dir}")
    for psg, hypnogram in pairs:
        out_path = convert_pair(psg, hypnogram, out_dir, args.channel)
        print(out_path)


if __name__ == "__main__":
    main()
