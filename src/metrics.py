"""Pointing-game metric: how much of a model's attribution mass actually
falls inside the ground-truth defect region."""

import numpy as np
import pandas as pd


def pointing_game_score(attribution: np.ndarray, mask: np.ndarray) -> float:
    """Fraction of total attribution mass falling inside a binary
    ground-truth mask. ``attribution`` is expected to already sum to ~1
    (see src.attribution.get_attribution), but this renormalizes
    defensively in case it doesn't.
    """
    mask = mask > 0
    total = attribution.sum()
    if total <= 0:
        return 0.0
    return float(attribution[mask].sum() / total)


def summarize_scores(records: list) -> pd.DataFrame:
    """records: list of {"model": str, "method": str, "defect_type": str, "score": float}.

    Returns mean pointing-game score per (model, method, defect_type), plus
    an "overall" row per (model, method) averaged across all scored images.
    """
    df = pd.DataFrame(records)
    per_type = df.groupby(["model", "method", "defect_type"], as_index=False)["score"].mean()
    overall = df.groupby(["model", "method"], as_index=False)["score"].mean()
    overall["defect_type"] = "overall"
    return pd.concat([per_type, overall], ignore_index=True)
