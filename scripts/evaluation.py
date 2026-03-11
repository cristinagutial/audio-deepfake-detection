"""
evaluation.py — EER Evaluation Script
Course-provided script for computing Equal Error Rate (EER).

Usage:
    python scripts/evaluation.py <prediction.pkl> <labels.pkl>

Example:
    python scripts/evaluation.py prediction.pkl data/dev/labels.pkl
"""

import sys
import pickle
import numpy as np
import pandas as pd


def calculate_eer(scores: np.ndarray, labels: np.ndarray):
    """
    Compute the Equal Error Rate (EER) and the decision threshold at EER.

    Parameters
    ----------
    scores : np.ndarray
        Continuous prediction scores (logits, probabilities, etc.).
        Higher values should correspond to the positive class (bonafide, label=1).
    labels : np.ndarray
        Ground-truth binary labels (1 = bonafide, 0 = deepfake).

    Returns
    -------
    eer : float
        Equal Error Rate (value between 0 and 1).
    threshold : float
        Decision threshold at the EER operating point.
    """
    scores_np = np.array(scores)
    labels_np = np.array(labels)

    sorted_indices = np.argsort(scores_np)
    sorted_scores = scores_np[sorted_indices]
    sorted_labels = labels_np[sorted_indices]

    n_bonafide = int(np.sum(labels_np == 1))
    n_spoof = int(np.sum(labels_np == 0))

    if n_bonafide == 0 or n_spoof == 0:
        print("Warning: Only one class present in labels. EER is undefined.")
        return 0.0, 0.0

    # False Acceptance Rate (FAR): fraction of spoofs accepted as bonafide
    false_accept_rate = np.concatenate(
        [[1.0], (n_spoof - np.cumsum(sorted_labels == 0)) / n_spoof]
    )
    # False Rejection Rate (FRR): fraction of bonafides rejected
    false_reject_rate = np.concatenate(
        [[0.0], np.cumsum(sorted_labels == 1) / n_bonafide]
    )

    eer_idx = np.argmin(np.abs(false_accept_rate - false_reject_rate))
    eer = float((false_accept_rate[eer_idx] + false_reject_rate[eer_idx]) / 2.0)

    THRESHOLD_EPSILON = 1e-6
    if eer_idx == 0:
        threshold = float(sorted_scores[0]) - THRESHOLD_EPSILON
    elif eer_idx >= len(sorted_scores):
        threshold = float(sorted_scores[-1]) + THRESHOLD_EPSILON
    else:
        threshold = float(sorted_scores[eer_idx - 1])

    return eer, threshold


def load_pkl(path: str) -> pd.DataFrame:
    with open(path, "rb") as f:
        return pd.read_pickle(f)


def main():
    if len(sys.argv) != 3:
        print("Usage: python scripts/evaluation.py <prediction.pkl> <labels.pkl>")
        sys.exit(1)

    pred_path, labels_path = sys.argv[1], sys.argv[2]

    print(f"Loading predictions from : {pred_path}")
    print(f"Loading labels from      : {labels_path}")

    pred_df = load_pkl(pred_path)
    labels_df = load_pkl(labels_path)

    # Align on uttid
    merged = pd.merge(pred_df, labels_df, on="uttid")
    if merged.empty:
        print("Error: No matching uttids between prediction and labels files.")
        sys.exit(1)

    scores = merged["predictions"].values.astype(float)
    labels = merged["label"].values.astype(int)

    eer, threshold = calculate_eer(scores, labels)

    print("\n" + "=" * 45)
    print(f"  Equal Error Rate (EER) : {eer * 100:.4f}%")
    print(f"  EER Threshold          : {threshold:.6f}")
    print(f"  Samples evaluated      : {len(merged)}")
    print("=" * 45)

    return eer


if __name__ == "__main__":
    main()
