"""
Precision/recall evaluation against labeled ground-truth pairs.
"""

import pandas as pd
from typing import dict as Dict


def evaluate_predictions(df_preds: pd.DataFrame,
                          df_ground_truth: pd.DataFrame) -> dict:
    """
    Compute precision, recall, F1 against a labeled ground-truth pairs file.

    Args:
        df_preds:        Predicted pairs — columns: record_id_l, record_id_r
        df_ground_truth: Labeled pairs — columns: record_id_l, record_id_r, is_match (bool)

    Returns:
        dict with precision, recall, f1, tp, fp, fn
    """
    def normalize_pair(a, b):
        return tuple(sorted([str(a), str(b)]))

    pred_pairs = set(
        normalize_pair(r["record_id_l"], r["record_id_r"])
        for _, r in df_preds.iterrows()
    )

    true_pairs = set(
        normalize_pair(r["record_id_l"], r["record_id_r"])
        for _, r in df_ground_truth[df_ground_truth["is_match"] == True].iterrows()
    )

    tp = len(pred_pairs & true_pairs)
    fp = len(pred_pairs - true_pairs)
    fn = len(true_pairs - pred_pairs)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    return {
        "precision": round(precision, 4),
        "recall":    round(recall, 4),
        "f1":        round(f1, 4),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
    }
