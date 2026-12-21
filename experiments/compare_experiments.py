"""Side-by-side comparison of all experiments, for the report.

    python experiments/compare_experiments.py
Writes analysis/comparison.json, analysis/comparison.md (tables ready for the report)
and figures_runs/experiments_overview.png.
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

EXPERIMENTS = {
    "results": "1. AUC",
    "results_logloss": "2. −log-loss",
    "results_cv": "3. −log-loss, CV 3-fold",
    "results_size": "4. −log-loss + size",
    "results_size64": "5. −log-loss + size, 64×64",
}
METHODS = ("ga", "random", "handmade", "ga_ens", "random_ens")
NAMES = {"ga": "GA", "random": "Random search", "handmade": "Hand-made", "ga_ens": "GA ensemble",
         "random_ens": "Random ensemble"}
COLORS = {"ga": "#2a6fdb", "random": "#d9822b", "handmade": "#6b6b6b", "ga_ens": "#0b3d91",
          "random_ens": "#8a4b0f"}
TESTS = ("ga_vs_random_search_fitness_mannwhitney", "ga_vs_random_test_auc_mannwhitney",
         "ga_vs_handmade_test_auc_wilcoxon", "ga_ens_vs_ga_test_auc_wilcoxon",
         "ga_ens_vs_random_ens_test_auc_mannwhitney", "ga_ens_vs_handmade_test_auc_wilcoxon")


def load(folder):
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / folder).glob("seed_*.json"))]
    return sorted((r for r in runs if all(m in r["final"] for m in METHODS)), key=lambda r: r["seed"])


def ci(v):
    v = np.asarray(v)
    h = st.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
    return float(v.mean() - h), float(v.mean() + h)


def main():
    data, table = {}, {}
    for folder, label in EXPERIMENTS.items():
        runs = load(folder)
        if len(runs) < 2:
            continue
        summary = json.loads((ROOT / folder / "summary.json").read_text(encoding="utf-8"))
        rows = {}
        for m in METHODS:
            auc = [r["final"][m]["test"]["auc"] for r in runs]
            rows[m] = {
                "auc_mean": float(np.mean(auc)), "auc_sd": float(np.std(auc, ddof=1)), "auc_ci95": ci(auc),
                "bal_acc_05": float(np.mean([r["final"][m]["test"]["balanced_accuracy"] for r in runs])),
                "bal_acc_youden": float(np.mean([r["final"][m]["test_youden"]["balanced_accuracy"] for r in runs])),
                "sens_youden": float(np.mean([r["final"][m]["test_youden"]["sensitivity"] for r in runs])),
                "spec_youden": float(np.mean([r["final"][m]["test_youden"]["specificity"] for r in runs])),
                "f1_youden": float(np.mean([r["final"][m]["test_youden"]["f1"] for r in runs])),
                "params_median": float(np.median([r["final"][m]["params"] for r in runs])),
            }
        data[folder] = {m: [r["final"][m]["test"]["auc"] for r in runs] for m in METHODS}
        table[folder] = {"label": label, "n_runs": len(runs), "methods": rows,
                         "tests": {k: summary.get(k) for k in TESTS},
                         "minutes_per_run": float(np.mean([r["seconds"] for r in runs]) / 60),
                         "ga_wins_vs_random": int(sum(r["final"]["ga"]["test"]["auc"] > r["final"]["random"]["test"]["auc"]
                                                      for r in runs)),
                         "generations_mean": float(np.mean([len(r["history"]) - 1 for r in runs])),
                         "trainings_mean": float(np.mean([len(r["ga_records"]) for r in runs]))}

    # Resolution: the same experiment at 28x28 and 64x64 (same seeds -> paired)
    extra = {}
    if "results_size" in data and "results_size64" in data:
        a, b = load("results_size"), load("results_size64")
        common = sorted({r["seed"] for r in a} & {r["seed"] for r in b})
        pa = {r["seed"]: r for r in a}; pb = {r["seed"]: r for r in b}
        for m in METHODS:
            x = [pb[s]["final"][m]["test"]["auc"] for s in common]
            y = [pa[s]["final"][m]["test"]["auc"] for s in common]
            extra[f"64_vs_28_{m}_wilcoxon"] = {"n": len(common), **(stats.wilcoxon_paired(x, y) or {})}
    out_dir = ROOT / "analysis"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps({"experiments": table, "resolution": extra}, indent=1),
                                             encoding="utf-8")

    # Markdown tables
    md = ["## Test AUC (mean ± SD over runs; 95% CI of the mean)", "",
          "| Experiment | runs | " + " | ".join(NAMES[m] for m in METHODS) + " |",
          "|---|---|" + "---|" * len(METHODS)]
    for f, t in table.items():
        cells = [f"{t['methods'][m]['auc_mean']:.4f} ± {t['methods'][m]['auc_sd']:.4f}<br>"
                 f"[{t['methods'][m]['auc_ci95'][0]:.4f}, {t['methods'][m]['auc_ci95'][1]:.4f}]" for m in METHODS]
        md.append(f"| {t['label']} | {t['n_runs']} | " + " | ".join(cells) + " |")
    md += ["", "## Balanced accuracy on test: threshold 0.5 → threshold chosen on validation (Youden)", "",
           "| Experiment | " + " | ".join(NAMES[m] for m in METHODS) + " |", "|---|" + "---|" * len(METHODS)]
    for f, t in table.items():
        md.append(f"| {t['label']} | " + " | ".join(
            f"{t['methods'][m]['bal_acc_05']:.3f} → {t['methods'][m]['bal_acc_youden']:.3f}" for m in METHODS) + " |")
    md += ["", "## Sensitivity / specificity on test at the Youden threshold", "",
           "| Experiment | " + " | ".join(NAMES[m] for m in METHODS) + " |", "|---|" + "---|" * len(METHODS)]
    for f, t in table.items():
        md.append(f"| {t['label']} | " + " | ".join(
            f"{t['methods'][m]['sens_youden']:.3f} / {t['methods'][m]['spec_youden']:.3f}" for m in METHODS) + " |")
    md += ["", "## Median number of parameters", "",
           "| Experiment | " + " | ".join(NAMES[m] for m in METHODS) + " |", "|---|" + "---|" * len(METHODS)]
    for f, t in table.items():
        md.append(f"| {t['label']} | " + " | ".join(f"{t['methods'][m]['params_median'] / 1000:.0f}k"
                                                     for m in METHODS) + " |")
    md += ["", "## Statistical tests (p; Holm-adjusted p; effect size r)", "",
           "| Experiment | " + " | ".join(TESTS) + " |", "|---|" + "---|" * len(TESTS)]
    for f, t in table.items():
        cells = []
        for k in TESTS:
            v = t["tests"].get(k)
            cells.append("—" if not v else f"{v['p']:.3f}; {v.get('p_holm', float('nan')):.3f}; {v['effect_r']:+.2f}")
        md.append(f"| {t['label']} | " + " | ".join(cells) + " |")
    md += ["", "## Search effort", "", "| Experiment | minutes per run | GA generations | trainings per search | "
           "GA beats random search on test |", "|---|---|---|---|---|"]
    for f, t in table.items():
        md.append(f"| {t['label']} | {t['minutes_per_run']:.1f} | {t['generations_mean']:.1f} | "
                  f"{t['trainings_mean']:.0f} | {t['ga_wins_vs_random']}/{t['n_runs']} |")
    if extra:
        md += ["", "## 64×64 vs 28×28 (experiment 4 settings, paired by seed, Wilcoxon)", "",
               "| Method | runs | mean AUC difference (64 − 28) | p | r |", "|---|---|---|---|---|"]
        for m in METHODS:
            v = extra[f"64_vs_28_{m}_wilcoxon"]
            if "p" in v:
                md.append(f"| {NAMES[m]} | {v['n']} | {v['mean_diff']:+.4f} | {v['p']:.2g} | {v['effect_r']:+.2f} |")
    (out_dir / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Overview figure: mean test AUC with 95% CI, per method and experiment
    fig, ax = plt.subplots(figsize=(10, 4.5))
    folders = list(table)
    w = 0.16
    for j, m in enumerate(METHODS):
        xs = np.arange(len(folders)) + (j - 2) * w
        means = [table[f]["methods"][m]["auc_mean"] for f in folders]
        lo = [means[i] - table[f]["methods"][m]["auc_ci95"][0] for i, f in enumerate(folders)]
        ax.errorbar(xs, means, yerr=lo, fmt="o", color=COLORS[m], label=NAMES[m], capsize=3)
    ax.set_xticks(range(len(folders)))
    ax.set_xticklabels([table[f]["label"] for f in folders], fontsize=9)
    ax.set(ylabel="test AUC (mean, 95% CI)", title="All experiments: final models on the test set")
    ax.legend(fontsize=8, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.3))
    fig.tight_layout()
    (ROOT / "figures_runs").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures_runs" / "experiments_overview.png", dpi=150)
    plt.close(fig)
    sys.stdout.reconfigure(encoding="utf-8")  # the tables use − and ×; the Windows console default is cp1252
    print("\n".join(md))


if __name__ == "__main__":
    main()
