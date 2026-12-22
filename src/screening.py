"""Screening-oriented evaluation: sensitivity/specificity, threshold choice, per-grade recall."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def pick_threshold(y_val, p_val, target_sensitivity=0.95):
    """Highest threshold that still catches `target_sensitivity` of abnormal validation cases.
    In screening a missed disease (false negative) costs far more than an extra referral."""
    fpr, tpr, thr = roc_curve(y_val, p_val)
    ok = np.where(tpr >= target_sensitivity)[0]
    return float(thr[ok[0]]) if len(ok) else 0.5


def screening_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return {"threshold": thr, "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
            "precision": tp / max(tp + fp, 1), "accuracy": (tp + tn) / len(y),
            "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
            "confusion": {"TP": tp, "FN": fn, "FP": fp, "TN": tn}}


def recall_by_grade(grades, p, thr):
    """Stretch goal: how often each severity grade is flagged (grade 0 = false-positive rate)."""
    out = {}
    for g in np.unique(grades):
        m = grades == g
        out[int(g)] = {"n": int(m.sum()), "flagged": float((p[m] >= thr).mean())}
    return out
