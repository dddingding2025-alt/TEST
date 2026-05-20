from __future__ import annotations

import numpy as np


def estimate_transition_log_probs(label_sequences: list[np.ndarray], n_classes: int = 5, alpha: float = 1.0) -> np.ndarray:
    counts = np.full((n_classes, n_classes), alpha, dtype=np.float64)
    for labels in label_sequences:
        for a, b in zip(labels[:-1], labels[1:]):
            counts[int(a), int(b)] += 1.0
    return np.log(counts / counts.sum(axis=1, keepdims=True))


def viterbi_smooth(log_probs: np.ndarray, transition_log_probs: np.ndarray, weight: float = 0.2) -> np.ndarray:
    n_steps, n_classes = log_probs.shape
    dp = np.zeros((n_steps, n_classes), dtype=np.float64)
    back = np.zeros((n_steps, n_classes), dtype=np.int64)
    dp[0] = log_probs[0]
    for t in range(1, n_steps):
        scores = dp[t - 1][:, None] + weight * transition_log_probs
        back[t] = scores.argmax(axis=0)
        dp[t] = log_probs[t] + scores.max(axis=0)
    pred = np.zeros(n_steps, dtype=np.int64)
    pred[-1] = dp[-1].argmax()
    for t in range(n_steps - 2, -1, -1):
        pred[t] = back[t + 1, pred[t + 1]]
    return pred
