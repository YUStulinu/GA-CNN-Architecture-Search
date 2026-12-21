"""Figures for the report/presentation, read from results/ and written to figures/.

    python experiments/make_figures.py           # from results/
    python experiments/make_figures.py --quick   # from results_quick/
    python experiments/make_figures.py --tag logloss   # from results_logloss/
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
COLORS = {"ga": "#2a6fdb", "random": "#d9822b", "handmade": "#6b6b6b", "ga_ens": "#0b3d91",
          "random_ens": "#8a4b0f"}
NAMES = {"ga": "Genetic algorithm", "random": "Random search", "handmade": "Hand-made CNN",
         "ga_ens": "GA ensemble", "random_ens": "Random ensemble"}
FITNESS_LABEL = {"auc": "validation AUC", "logloss": "minus validation log-loss"}


def pad(series):
    """Runs stop at different generations (stagnation): repeat each run's last value."""
    n = max(len(s) for s in series)
    return np.array([list(s) + [s[-1]] * (n - len(s)) for s in series])


def band(ax, x, rows, color, label):
    m, s = rows.mean(0), rows.std(0)
    ax.plot(x, m, color=color, label=label)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.2)


def best_so_far(records):
    return np.maximum.accumulate([r["fitness"] for r in records])


def main():
    global RESULTS, FIGURES
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="use results_quick/")
    p.add_argument("--tag", default="", help="use results_<tag>/ and write figures_<tag>/")
    a = p.parse_args()
    suffix = "_quick" if a.quick else f"_{a.tag}" if a.tag else ""
    RESULTS, FIGURES = ROOT / f"results{suffix}", ROOT / f"figures{suffix}"
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob("seed_*.json"))]
    if not runs:
        raise SystemExit("No results yet: run experiments/run_all.py first.")
    FIGURES.mkdir(exist_ok=True)

    # 1. Convergence: best and mean fitness per generation (mean +/- std over seeds)
    fig, ax = plt.subplots(figsize=(7, 4))
    best = pad([[h["best"] for h in r["history"]] for r in runs])
    mean = pad([[h["mean"] for h in r["history"]] for r in runs])
    x = np.arange(best.shape[1])
    band(ax, x, best, COLORS["ga"], "best in population")
    band(ax, x, mean, "#7fb3ff", "population mean")
    ax.set(xlabel="generation", ylabel=f"fitness ({FITNESS_LABEL[runs[0]['args'].get('fitness', 'auc')]})",
           title=f"GA convergence ({len(runs)} seeds)")
    ax.legend()
    fig.tight_layout(); fig.savefig(FIGURES / "convergence.png", dpi=150); plt.close(fig)

    # 2. GA vs random search at equal budget
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in ("ga", "random"):
        rows = pad([best_so_far(r[f"{m}_records"]) for r in runs])
        band(ax, np.arange(1, rows.shape[1] + 1), rows, COLORS[m], NAMES[m])
    ax.set(xlabel="number of trained networks", ylabel="best fitness so far",
           title="GA vs random search, same budget")
    ax.legend()
    fig.tight_layout(); fig.savefig(FIGURES / "ga_vs_random.png", dpi=150); plt.close(fig)

    # 3. Population diversity
    fig, ax = plt.subplots(figsize=(7, 3.5))
    div = pad([[h["diversity"] for h in r["history"]] for r in runs])
    band(ax, np.arange(div.shape[1]), div, COLORS["ga"], "diversity")
    ax.set(xlabel="generation", ylabel="mean Hamming distance", title="Population diversity")
    fig.tight_layout(); fig.savefig(FIGURES / "diversity.png", dpi=150); plt.close(fig)

    # 4. Size vs performance, with the Pareto front of GA individuals
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in ("random", "ga"):
        recs = [rec for r in runs for rec in r[f"{m}_records"]]
        ax.scatter([rec["params"] for rec in recs], [rec["val_auc"] for rec in recs],
                   s=12, alpha=0.5, color=COLORS[m], label=NAMES[m])
    ga = sorted(((rec["params"], rec["val_auc"]) for r in runs for rec in r["ga_records"]))
    front, top = [], -np.inf
    for p, a in ga:  # fewer parameters first: keep each point that beats all smaller ones
        if a > top:
            front.append((p, a)); top = a
    ax.plot(*zip(*front), color="black", drawstyle="steps-post", label="Pareto front (GA)")
    ax.set(xscale="log", xlabel="number of parameters", ylabel="validation AUC",
           title="Network size vs performance")
    ax.legend()
    fig.tight_layout(); fig.savefig(FIGURES / "params_vs_auc.png", dpi=150); plt.close(fig)

    # 5. Test AUC per method over seeds
    methods = tuple(m for m in NAMES if all(m in r["final"] for r in runs))
    fig, ax = plt.subplots(figsize=(1.6 * len(methods) + 1.5, 4))
    data = [[r["final"][m]["test"]["auc"] for r in runs] for m in methods]
    ax.boxplot(data, tick_labels=[NAMES[m].replace(" ", "\n", 1) for m in methods])
    for i, d in enumerate(data, 1):
        ax.scatter(np.full(len(d), i) + np.random.default_rng(i).uniform(-0.08, 0.08, len(d)), d,
                   color=COLORS[methods[i - 1]], s=18, zorder=3)
    ax.set(ylabel="test AUC", title=f"Final models on the test set ({len(runs)} seeds)")
    fig.tight_layout(); fig.savefig(FIGURES / "test_auc_boxplot.png", dpi=150); plt.close(fig)

    # 6. ROC curves and GA confusion matrix for the first seed
    seed = runs[0]["seed"]
    probs = np.load(RESULTS / f"test_proba_seed_{seed}.npz")
    y = probs["y_test"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for m in methods:
        fpr, tpr, _ = roc_curve(y, probs[m])
        ax1.plot(fpr, tpr, color=COLORS[m], label=f"{NAMES[m]} (AUC={runs[0]['final'][m]['test']['auc']:.3f})")
    ax1.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax1.set(xlabel="1 - specificity", ylabel="sensitivity", title=f"ROC on test (seed {seed})")
    ax1.legend(loc="lower right")
    thr = runs[0]["final"]["ga"].get("threshold", 0.5)  # chosen on validation (Youden), when available
    cm = confusion_matrix(y, (probs["ga"] >= thr).astype(int))
    ax2.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax2.text(j, i, str(v), ha="center", va="center", fontsize=14)
    ax2.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["normal", "pneumonia"],
            yticklabels=["normal", "pneumonia"], xlabel="predicted", ylabel="true",
            title=f"GA model: confusion matrix (threshold {thr:.2f})")
    fig.tight_layout(); fig.savefig(FIGURES / "test_roc_confusion.png", dpi=150); plt.close(fig)

    print(f"Figures written to {FIGURES}")


if __name__ == "__main__":
    main()
