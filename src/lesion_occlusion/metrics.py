"""AUROC with patient-level bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def _patient_resamples(patients: np.ndarray, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    unique, inverse = np.unique(patients, return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(len(unique))]
    for _ in range(n_boot):
        chosen = rng.integers(0, len(unique), len(unique))
        yield np.concatenate([members[i] for i in chosen])


def auroc_ci(labels, scores, patients, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    labels, scores = np.asarray(labels), np.asarray(scores)
    point = roc_auc_score(labels, scores)
    draws = []
    for idx in _patient_resamples(np.asarray(patients), n_boot, seed):
        if labels[idx].min() != labels[idx].max():
            draws.append(roc_auc_score(labels[idx], scores[idx]))
    low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return {"auroc": point, "ci_low": low, "ci_high": high}


def paired_auroc_difference(labels, scores_a, scores_b, patients, n_boot: int = 2000, seed: int = 0) -> dict:
    """Difference AUROC(a) - AUROC(b) on the same images, with a two-sided bootstrap p-value."""
    labels = np.asarray(labels)
    scores_a, scores_b = np.asarray(scores_a), np.asarray(scores_b)
    point = roc_auc_score(labels, scores_a) - roc_auc_score(labels, scores_b)
    draws = []
    for idx in _patient_resamples(np.asarray(patients), n_boot, seed):
        if labels[idx].min() != labels[idx].max():
            draws.append(roc_auc_score(labels[idx], scores_a[idx]) - roc_auc_score(labels[idx], scores_b[idx]))
    draws = np.asarray(draws)
    low, high = np.quantile(draws, [0.025, 0.975])
    p_value = min(1.0, 2 * min((draws <= 0).mean(), (draws >= 0).mean()))
    return {"difference": point, "ci_low": low, "ci_high": high, "p_value": p_value}


def summarise(predictions: pd.DataFrame, reference: str = "full", n_boot: int = 2000) -> pd.DataFrame:
    """One row per condition: AUROC with CI and its paired difference from ``reference``.

    ``predictions`` holds one row per image and condition, with columns
    ``condition``, ``image_key``, ``patient_id``, ``malignant`` and ``score``.
    """
    wide = predictions.pivot_table(index=["image_key", "patient_id", "malignant"], columns="condition", values="score")
    wide = wide.reset_index()
    rows = []
    for condition in [c for c in wide.columns if c not in ("image_key", "patient_id", "malignant")]:
        row = {"condition": condition}
        row.update(auroc_ci(wide["malignant"], wide[condition], wide["patient_id"], n_boot))
        if condition != reference:
            diff = paired_auroc_difference(
                wide["malignant"], wide[condition], wide[reference], wide["patient_id"], n_boot
            )
            row.update({f"delta_{k}": v for k, v in diff.items()})
        rows.append(row)
    return pd.DataFrame(rows)
