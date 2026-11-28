import numpy as np
from sklearn.metrics import average_precision_score


def skill(y, pred, prob=None, climatology: float | None = None) -> dict:
    """Skill of a yes/no forecast (pred) and, when given, of its probability. y, pred are boolean arrays."""
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp, fn, fp, tn = ((y & pred).sum(), (y & ~pred).sum(), (~y & pred).sum(), (~y & ~pred).sum())
    pos, neg = tp + fn, fp + tn
    denominator = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    out = {
        "n": len(y),
        "base_rate": y.mean() if len(y) else np.nan,
        "tss": tp / pos - fp / neg if pos and neg else np.nan,
        "hss": 2 * (tp * tn - fn * fp) / denominator if denominator else np.nan,
    }
    if prob is not None:
        prob = np.asarray(prob, float)
        out["pr_auc"] = average_precision_score(y, prob) if pos else np.nan
        out["brier"] = ((prob - y) ** 2).mean() if len(y) else np.nan
        if climatology is not None:
            reference = ((climatology - y) ** 2).mean()
            out["bss"] = 1 - out["brier"] / reference if reference else np.nan
    return out


def best_threshold(y, prob, grid=None) -> float:
    """Threshold that maximises TSS."""
    grid = np.linspace(0.01, 0.99, 99) if grid is None else grid
    scores = [skill(y, np.asarray(prob) >= g)["tss"] for g in grid]
    return float(grid[int(np.nanargmax(scores))])
