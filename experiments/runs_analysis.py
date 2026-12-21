"""How many independent runs does each experiment need?

For every experiment (results folder) it measures, as a function of the number of
runs n (seeds):
  1. precision: half-width of the 95% t confidence interval of the mean test AUC;
  2. stability: the running mean over seeds 0..n-1;
  3. power: by bootstrap, drawing n of the N runs with replacement (2000 times), the
     share of subsets in which a comparison is significant (p < 0.05);
and gives, per method, the number of runs needed for a target precision
(n = (t * s / E)^2) and, per comparison, the runs needed for 80% power
(sample-size formulas, extrapolated from the observed effect: see runs_for_power).

    python experiments/runs_analysis.py
Writes analysis/runs_analysis.json and figures_runs/*.png.
"""
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats as st  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import stats  # noqa: E402

EXPERIMENTS = {  # folder -> label used in the report
    "results": "Exp. 1: AUC",
    "results_logloss": "Exp. 2: log-loss",
    "results_cv": "Exp. 3: log-loss + CV",
    "results_size": "Exp. 4: log-loss + size",
    "results_size64": "Exp. 5: log-loss + size, 64x64",
}
METHODS = ("ga", "random", "handmade", "ga_ens", "random_ens")
NAMES = {"ga": "GA", "random": "Random search", "handmade": "Hand-made", "ga_ens": "GA ensemble",
         "random_ens": "Random ensemble"}
COLORS = {"ga": "#2a6fdb", "random": "#d9822b", "handmade": "#6b6b6b", "ga_ens": "#0b3d91",
          "random_ens": "#8a4b0f"}
PRECISION_TARGETS = (0.005, 0.002, 0.001)  # +/- AUC of the 95% CI of the mean
N_SUB = 2000


def load(folder):
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / folder).glob("seed_*.json"))]
    runs = [r for r in runs if all(m in r["final"] for m in METHODS)]
    return sorted(runs, key=lambda r: r["seed"])


def half_width(v):
    v = np.asarray(v)
    return float(st.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)))


def runs_for_precision(sd, target):
    """Smallest n with t_{0.975,n-1} * sd / sqrt(n) <= target."""
    for n in range(2, 100_000):
        if st.t.ppf(0.975, n - 1) * sd / math.sqrt(n) <= target:
            return n
    return None


def runs_for_power(a, b, kind, power=0.8, alpha=0.05):
    """Runs per method for 80% power, extrapolated from the observed effect.

    Mann-Whitney (Noether 1987): with P = P(X > Y) = (r + 1)/2,
        N_total = (z_{1-a/2} + z_{power})^2 / (3 (P - 0.5)^2), half of it per method.
    Wilcoxon signed-rank: paired t-test sample size n = ((z_{1-a/2} + z_{power}) s_d / mean_d)^2,
        divided by the test's asymptotic relative efficiency 3/pi.
    """
    z = st.norm.ppf(1 - alpha / 2) + st.norm.ppf(power)
    if kind == "mw":
        r = stats.mann_whitney(a, b)["effect_r"]
        p = (r + 1) / 2
        return None if abs(p - 0.5) < 1e-9 else math.ceil(z ** 2 / (3 * (p - 0.5) ** 2) / 2)
    d = np.asarray(a) - np.asarray(b)
    if abs(d.mean()) < 1e-12:
        return None
    return math.ceil((z * d.std(ddof=1) / abs(d.mean())) ** 2 / (3 / math.pi))


def comparisons(runs):
    auc = {m: np.array([r["final"][m]["test"]["auc"] for r in runs]) for m in METHODS}
    search = {m: np.array([max(x["fitness"] for x in r[f"{m}_records"]) for r in runs]) for m in ("ga", "random")}
    return {  # name -> (a, b, test)
        "GA vs random search (search fitness, MW)": (search["ga"], search["random"], "mw"),
        "GA vs random search (test AUC, MW)": (auc["ga"], auc["random"], "mw"),
        "GA vs hand-made (test AUC, Wilcoxon)": (auc["ga"], auc["handmade"], "wx"),
        "GA ensemble vs hand-made (test AUC, Wilcoxon)": (auc["ga_ens"], auc["handmade"], "wx"),
        "GA ensemble vs GA (test AUC, Wilcoxon)": (auc["ga_ens"], auc["ga"], "wx"),
    }


def pvalue(a, b, kind):
    res = stats.mann_whitney(a, b) if kind == "mw" else stats.wilcoxon_paired(a, b)
    return 1.0 if res is None else res["p"]


def analyse(folder, runs, rng):
    N = len(runs)
    auc = {m: np.array([r["final"][m]["test"]["auc"] for r in runs]) for m in METHODS}
    ns = list(range(3, N + 1))
    out = {"label": EXPERIMENTS[folder], "n_runs": N, "methods": {}, "comparisons": {}}
    for m in METHODS:
        v = auc[m]
        sd = float(v.std(ddof=1))
        running = [float(v[:n].mean()) for n in range(1, N + 1)]
        # first n after which the running mean stays within +/-0.001 of the final mean
        stable = next(n for n in range(1, N + 1) if all(abs(x - running[-1]) <= 0.001 for x in running[n - 1:]))
        out["methods"][m] = {
            "mean": float(v.mean()), "sd": sd, "ci95_half_width": half_width(v),
            "running_mean": running,
            "half_width_by_n": {n: float(np.mean([half_width(rng.choice(v, n, replace=False))
                                                  for _ in range(200)])) for n in ns},
            "runs_for_precision": {str(t): runs_for_precision(sd, t) for t in PRECISION_TARGETS},
            "running_mean_stable_from": stable,
        }
    for name, (a, b, kind) in comparisons(runs).items():
        power = {}
        for n in ns:
            hits = 0
            for _ in range(N_SUB):
                # with replacement: without it, at n = N every draw is the full sample and power jumps to 0 or 1
                idx = rng.choice(N, n, replace=True)  # same seeds for both methods
                hits += pvalue(a[idx], b[idx], kind) < 0.05
            power[n] = hits / N_SUB
        full = stats.mann_whitney(a, b) if kind == "mw" else stats.wilcoxon_paired(a, b)
        reach = next((n for n in ns if power[n] >= 0.8), None)
        out["comparisons"][name] = {
            "p_all_runs": full["p"] if full else None, "effect_r": full["effect_r"] if full else None,
            "power_by_n": power, "runs_for_80pct_power_observed": reach,
            "runs_for_80pct_power_formula": runs_for_power(a, b, kind) if full else None,
        }
    return out


def plot(results, figdir):
    figdir.mkdir(exist_ok=True)
    folders = list(results)
    # 1. CI half-width vs n, per experiment (GA, GA ensemble, hand-made)
    fig, axes = plt.subplots(1, len(folders), figsize=(4 * len(folders), 3.6), sharey=True, squeeze=False)
    for ax, f in zip(axes[0], folders):
        for m in ("ga", "random", "ga_ens", "handmade"):
            hw = results[f]["methods"][m]["half_width_by_n"]
            ax.plot(list(map(int, hw)), list(hw.values()), color=COLORS[m], label=NAMES[m])
        ax.axhline(0.002, color="k", ls=":", lw=0.8)
        ax.set(title=results[f]["label"], xlabel="number of runs n")
    axes[0][0].set_ylabel("95% CI half-width of mean test AUC")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(figdir / "ci_halfwidth_vs_runs.png", dpi=150); plt.close(fig)

    # 2. Running mean of test AUC over seeds
    fig, axes = plt.subplots(1, len(folders), figsize=(4 * len(folders), 3.6), sharey=True, squeeze=False)
    for ax, f in zip(axes[0], folders):
        for m in ("ga", "random", "ga_ens", "handmade"):
            rm = results[f]["methods"][m]["running_mean"]
            ax.plot(range(1, len(rm) + 1), rm, color=COLORS[m], label=NAMES[m])
        ax.set(title=results[f]["label"], xlabel="number of runs n")
    axes[0][0].set_ylabel("running mean of test AUC")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(figdir / "running_mean_vs_runs.png", dpi=150); plt.close(fig)

    # 3. Power vs n for each comparison
    names = list(next(iter(results.values()))["comparisons"])
    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.6), sharey=True)
    for ax, c in zip(axes, names):
        for i, f in enumerate(folders):
            pw = results[f]["comparisons"][c]["power_by_n"]
            ax.plot(list(map(int, pw)), list(pw.values()), color=plt.cm.viridis(i / max(1, len(folders) - 1)),
                    label=results[f]["label"])
        ax.axhline(0.8, color="k", ls=":", lw=0.8)
        ax.set(title=c, xlabel="number of runs n", ylim=(0, 1.02))
        ax.title.set_fontsize(8)
    axes[0].set_ylabel("power (share of p < 0.05)")
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(figdir / "power_vs_runs.png", dpi=150); plt.close(fig)


def main():
    rng = np.random.default_rng(0)
    results = {}
    for folder in EXPERIMENTS:
        runs = load(folder)
        if len(runs) >= 5:
            print(f"{folder}: {len(runs)} runs")
            results[folder] = analyse(folder, runs, rng)
    out_dir = ROOT / "analysis"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "runs_analysis.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    plot(results, ROOT / "figures_runs")
    for f, r in results.items():
        print(f"\n== {r['label']} ({r['n_runs']} runs)")
        for m, d in r["methods"].items():
            print(f"  {m:10s} mean={d['mean']:.4f} sd={d['sd']:.4f} +/-{d['ci95_half_width']:.4f}  "
                  f"runs for +/-0.005/0.002/0.001: {list(d['runs_for_precision'].values())}  "
                  f"stable from n={d['running_mean_stable_from']}")
        for c, d in r["comparisons"].items():
            print(f"  {c}: p={d['p_all_runs']:.4f} r={d['effect_r']:+.2f}  80% power at n="
                  f"{d['runs_for_80pct_power_observed']} (observed), {d['runs_for_80pct_power_formula']} (formula)")


if __name__ == "__main__":
    main()
