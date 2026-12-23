"""Statistical comparison of methods across independent runs (courses 1-3)."""
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


def describe(values):
    v = np.asarray(values, dtype=float)
    return {"n": int(len(v)), "mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}


def mann_whitney(a, b):
    """Two samples compared without pairing (GA runs vs random-search runs), two-sided.

    Effect size: rank-biserial correlation r = 2U/(n1*n2) - 1 in [-1, 1]
    (equal to Cliff's delta; > 0 means `a` tends to be larger).
    """
    if len(a) < 2 or len(b) < 2:
        return None
    res = stats.mannwhitneyu(a, b, alternative="two-sided")
    r = 2 * res.statistic / (len(a) * len(b)) - 1
    return {"U": float(res.statistic), "p": float(res.pvalue), "effect_r": float(r)}


def wilcoxon_paired(a, b):
    """Paired samples (same seed, two methods), two-sided.

    Effect size: matched-pairs rank-biserial r = (W+ - W-)/(W+ + W-) in [-1, 1]
    (> 0 means `a` tends to be larger).
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if len(d) < 2 or np.allclose(d, 0):
        return None
    res = stats.wilcoxon(a, b)
    nz = d[d != 0]
    ranks = stats.rankdata(np.abs(nz))
    w_plus, w_minus = ranks[nz > 0].sum(), ranks[nz < 0].sum()
    return {"W": float(res.statistic), "p": float(res.pvalue),
            "effect_r": float((w_plus - w_minus) / (w_plus + w_minus)),
            "mean_diff": float(d.mean())}


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values for a family of tests (same order as input)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj.tolist()


def bootstrap_auc_ci(y_true, proba, n_boot=2000, alpha=0.05, seed=0):
    """Percentile bootstrap confidence interval for the test AUC."""
    rng = np.random.default_rng(seed)
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) == 2:
            aucs.append(roc_auc_score(y_true[idx], proba[idx]))
    lo, hi = np.quantile(aucs, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)
