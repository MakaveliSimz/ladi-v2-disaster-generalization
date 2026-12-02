"""Multi-label evaluation metrics (methodology §7.2).

AP-based metrics need no threshold. Threshold-based metrics use per-label
thresholds (tuned on out-of-fold development predictions only) or 0.5.
Labels without both classes in the evaluated set get AP and/or AUROC = None and
are excluded from macro means; exclusions are listed in the output.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, hamming_loss, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score)

from . import config as C


def _nanmean(values):
    v = [x for x in values if x is not None]
    return float(np.mean(v)) if v else None


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, thresholds=0.5,
                    labels: list[str] = C.LABELS) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_true.shape != y_prob.shape or y_true.shape[1] != len(labels):
        raise ValueError("y_true / y_prob shape mismatch")
    thr = np.full(len(labels), thresholds, dtype=float) if np.isscalar(thresholds) else np.asarray(thresholds, float)
    y_pred = (y_prob >= thr).astype(int)

    per = {}
    for j, name in enumerate(labels):
        t, p = y_true[:, j], y_prob[:, j]
        n_pos = int(t.sum())
        has_pos, has_both = n_pos > 0, 0 < n_pos < len(t)
        prec, rec, f1, _ = precision_recall_fscore_support(t, y_pred[:, j], average="binary", zero_division=0)
        per[name] = {
            "n_pos": n_pos,
            "ap": float(average_precision_score(t, p)) if has_pos else None,
            "auroc": float(roc_auc_score(t, p)) if has_both else None,
            "precision": float(prec), "recall": float(rec), "f1": float(f1),
            "threshold": float(thr[j]),
        }

    _, _, f1_micro, _ = precision_recall_fscore_support(y_true, y_pred, average="micro", zero_division=0)
    out = {
        "n_images": int(len(y_true)),
        "mAP": _nanmean(per[l]["ap"] for l in labels),
        "damage_mAP": _nanmean(per[l]["ap"] for l in labels if l in C.DAMAGE_LABELS),
        "macro_auroc": _nanmean(per[l]["auroc"] for l in labels),
        "macro_f1": float(np.mean([per[l]["f1"] for l in labels])),
        "micro_f1": float(f1_micro),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "ap_excluded_labels": [l for l in labels if per[l]["ap"] is None],
        "auroc_excluded_labels": [l for l in labels if per[l]["auroc"] is None],
        "per_label": per,
    }
    return out


def tune_thresholds(y_true: np.ndarray, y_prob: np.ndarray, labels: list[str] = C.LABELS) -> np.ndarray:
    """Per-label threshold maximising F1. For use on development OOF predictions ONLY."""
    thr = np.full(len(labels), 0.5)
    for j in range(len(labels)):
        t = np.asarray(y_true)[:, j]
        if t.sum() == 0 or t.sum() == len(t):
            continue
        p, r, th = precision_recall_curve(t, np.asarray(y_prob)[:, j])
        f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
        thr[j] = float(th[int(np.argmax(f1))])
    return thr
