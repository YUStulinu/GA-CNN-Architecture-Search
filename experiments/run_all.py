"""Full experiment: GA vs random search vs hand-made CNN, over several seeds.

For each seed:
  1. GA searches architectures; fitness = a validation score after a short training.
  2. Random search gets exactly the same number of distinct trainings.
  3. Final models are retrained fully (early stopping on validation) and evaluated
     ONCE on the test set:
       ga, random, handmade      the best architecture of each search, and the hand-made CNN
       ga_ens, random_ens        mean prediction of the top-K distinct architectures of each search
     For each model the decision threshold is also chosen on validation (Youden's J),
     besides the default 0.5.
Results go to results/seed_<n>.json; the summary over seeds to results/summary.json.

Run from the project folder:
    python experiments/run_all.py            # full run (10 seeds, takes hours)
    python experiments/run_all.py --quick    # smoke test, a few minutes

Seeds that are already done are skipped; seeds saved by an older version of this
script (without ensembles / tuned threshold) only get their final models recomputed.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import stats  # noqa: E402
from src.data import load_pneumonia, subset  # noqa: E402
from src.ga import CachedEvaluator, random_search, run_ga  # noqa: E402
from src.genome import HANDMADE, decode, describe  # noqa: E402
from src.model import count_params  # noqa: E402
from src.train import (fitness, fitness_cv, metrics, predict_proba, train_model,  # noqa: E402
                       youden_threshold)

RESULTS = ROOT / "results"
METHODS = ("ga", "random", "handmade", "ga_ens", "random_ens")
# Settings that define an experiment: adding seeds to a results folder must not change them.
SEARCH_KEYS = {"size": 28, "pop": 20, "gens": 15, "pc": 0.8, "pm": None, "k": 3, "elite": 2, "stall": 5,
               "search_epochs": 3, "fit_fraction": 1.0, "size_penalty": 0.0, "fitness": "auc", "cv_folds": 0}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--size", type=int, default=28, choices=(28, 64), help="image resolution")
    p.add_argument("--pop", type=int, default=20, help="population size")
    p.add_argument("--gens", type=int, default=15, help="max generations")
    p.add_argument("--pc", type=float, default=0.8, help="crossover probability")
    p.add_argument("--pm", type=float, default=None, help="per-gene mutation probability (default 1/L)")
    p.add_argument("--k", type=int, default=3, help="tournament size")
    p.add_argument("--elite", type=int, default=2)
    p.add_argument("--stall", type=int, default=5, help="stop after this many generations without improvement")
    p.add_argument("--search-epochs", type=int, default=3, help="epochs per fitness evaluation")
    p.add_argument("--fit-fraction", type=float, default=1.0, help="fraction of train set used inside fitness")
    p.add_argument("--size-penalty", type=float, default=0.0, help="lambda in score - lambda*log10(params)")
    p.add_argument("--fitness", choices=("auc", "logloss"), default="auc",
                   help="validation AUC, or minus validation log-loss")
    p.add_argument("--cv-folds", type=int, default=0,
                   help="if >1, fitness = mean over stratified k-fold CV on the train set (val left untouched)")
    p.add_argument("--ensemble", type=int, default=5, help="architectures in the top-K ensembles")
    p.add_argument("--tag", default="", help="write to results_<tag>/ instead of results/")
    p.add_argument("--final-epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--quick", action="store_true", help="tiny budget to check that everything runs")
    p.add_argument("--force", action="store_true", help="recompute seeds that already have results")
    a = p.parse_args()
    if a.quick:
        a.seeds, a.pop, a.gens, a.stall = a.seeds[:2], 6, 2, 99
        a.search_epochs, a.fit_fraction, a.final_epochs, a.patience = 1, 0.3, 3, 2
        a.ensemble = 3
    return a


def top_archs(best, records, k):
    """The best architecture first, then the next best distinct ones by search fitness."""
    others = [r["arch"] for r in sorted(records, key=lambda r: -r["fitness"])
              if describe(r["arch"]) != describe(best)]
    return [best] + others[:k - 1]


def finalize(seed, best_ga, best_rs, ga_records, rs_records, data, final_epochs, patience, k):
    """Retrain the final models with early stopping and evaluate them once on test."""
    train, val, test = data["train"], data["val"], data["test"]
    y_val, y_test = val[1].cpu().numpy(), test[1].cpu().numpy()
    trained = {}  # one training per distinct architecture, shared by single models and ensembles

    def run(arch):
        key = describe(arch)
        if key not in trained:
            model, _ = train_model(arch, train, val, final_epochs, seed, patience=patience)
            trained[key] = (predict_proba(model, val[0]), predict_proba(model, test[0]), count_params(model))
        return trained[key]

    members = {"ga": [best_ga], "random": [best_rs], "handmade": [HANDMADE],
               "ga_ens": top_archs(best_ga, ga_records, k), "random_ens": top_archs(best_rs, rs_records, k)}
    final, probas = {}, {}
    for name in METHODS:
        outs = [run(a) for a in members[name]]
        p_val = np.mean([o[0] for o in outs], axis=0)
        p_test = np.mean([o[1] for o in outs], axis=0)
        thr = youden_threshold(y_val, p_val)
        probas[name] = p_test
        final[name] = {
            "arch": members[name][0], "archs": members[name],
            "description": " | ".join(describe(a) for a in members[name]),
            "params": int(sum(o[2] for o in outs)), "val_auc": float(roc_auc_score(y_val, p_val)),
            "threshold": thr, "test": metrics(y_test, p_test), "test_youden": metrics(y_test, p_test, thr),
            "test_auc_ci95": stats.bootstrap_auc_ci(y_test, p_test, seed=seed),
        }
        more = f" (+{len(outs) - 1} more)" if len(outs) > 1 else ""
        print(f"[seed {seed}] {name:10s} test AUC={final[name]['test']['auc']:.4f}  "
              f"bal.acc@Youden={final[name]['test_youden']['balanced_accuracy']:.3f}  "
              f"{describe(members[name][0])}{more}")
    return final, probas, y_test


def save(out, probas, y_test):
    seed = out["seed"]
    (RESULTS / f"seed_{seed}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    np.savez(RESULTS / f"test_proba_seed_{seed}.npz", y_test=y_test, **probas)


def run_seed(seed, data, args, device):
    t0 = time.time()
    train, val = data["train"], data["val"]
    train_fit = subset(*train, args.fit_fraction, seed)

    def fitness_fn(arch):  # same seed for every evaluation inside a run: a fair comparison
        if args.cv_folds > 1:
            return fitness_cv(arch, train_fit, args.cv_folds, args.search_epochs, seed,
                              args.size_penalty, args.fitness)
        return fitness(arch, train_fit, val, args.search_epochs, seed, args.size_penalty, args.fitness)

    print(f"[seed {seed}] genetic algorithm")
    ga_eval = CachedEvaluator(fitness_fn)
    best_ga, history = run_ga(ga_eval, np.random.default_rng(seed), args.pop, args.gens,
                              args.pc, args.pm, args.k, args.elite, args.stall)

    print(f"[seed {seed}] random search with the same budget ({ga_eval.n_evals} trainings)")
    rs_eval = CachedEvaluator(fitness_fn)
    best_rs = random_search(rs_eval, np.random.default_rng(seed + 10_000), ga_eval.n_evals)
    search_seconds = time.time() - t0

    final, probas, y_test = finalize(seed, decode(best_ga), decode(best_rs), ga_eval.records, rs_eval.records,
                                     data, args.final_epochs, args.patience, args.ensemble)
    out = {"seed": seed, "args": vars(args), "device": str(device), "seconds": time.time() - t0,
           "search_seconds": search_seconds, "history": history, "ga_records": ga_eval.records,
           "random_records": rs_eval.records, "final": final}
    save(out, probas, y_test)


def refinalize(out, path, data, args):
    """Recompute only the final models of a seed saved by the older script version.

    Training is deterministic, so the single models must reproduce the old test AUC.
    """
    seed, old = out["seed"], out["final"]
    t0 = time.time()
    print(f"[seed {seed}] recomputing final models (ensembles, tuned threshold)")
    final, probas, y_test = finalize(seed, old["ga"]["arch"], old["random"]["arch"], out["ga_records"],
                                     out["random_records"], data, args.final_epochs, args.patience, args.ensemble)
    for m in ("ga", "random", "handmade"):
        d = abs(final[m]["test"]["auc"] - old[m]["test"]["auc"])
        if d > 1e-6:
            print(f"  WARNING: {m} test AUC changed by {d:.2e} on retraining")
    out["final"] = final
    out["finalize_seconds"] = time.time() - t0
    out["args"]["ensemble"] = args.ensemble
    save(out, probas, y_test)


def check_same_experiment(saved_args, args, path):
    for key, default in SEARCH_KEYS.items():
        old, new = saved_args.get(key, default), getattr(args, key)
        if old != new:
            raise SystemExit(f"{path}: saved with {key}={old!r}, this run has {key}={new!r}. "
                             f"Use the same settings, or another --tag.")


def summarise():
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob("seed_*.json"))]
    runs = [r for r in runs if all(m in r["final"] for m in METHODS)]
    if not runs:
        return
    auc = {m: [r["final"][m]["test"]["auc"] for r in runs] for m in METHODS}
    search_best = {m: [max(rec["fitness"] for rec in r[f"{m}_records"]) for r in runs] for m in ("ga", "random")}
    tests = {
        "ga_vs_random_search_fitness_mannwhitney": stats.mann_whitney(search_best["ga"], search_best["random"]),
        "ga_vs_random_test_auc_mannwhitney": stats.mann_whitney(auc["ga"], auc["random"]),
        "ga_vs_handmade_test_auc_wilcoxon": stats.wilcoxon_paired(auc["ga"], auc["handmade"]),
        "ga_ens_vs_ga_test_auc_wilcoxon": stats.wilcoxon_paired(auc["ga_ens"], auc["ga"]),
        "ga_ens_vs_random_ens_test_auc_mannwhitney": stats.mann_whitney(auc["ga_ens"], auc["random_ens"]),
        "ga_ens_vs_handmade_test_auc_wilcoxon": stats.wilcoxon_paired(auc["ga_ens"], auc["handmade"]),
    }
    valid = [k for k, v in tests.items() if v is not None]
    for k, p_adj in zip(valid, stats.holm([tests[k]["p"] for k in valid])):
        tests[k]["p_holm"] = p_adj
    metric_names = ("balanced_accuracy", "f1", "sensitivity", "specificity")

    def mean_metrics(field):
        return {m: {k: float(np.mean([r["final"][m][field][k] for r in runs])) for k in metric_names}
                for m in METHODS}

    summary = {
        "seeds": [r["seed"] for r in runs],
        "test_auc": {m: stats.describe(v) for m, v in auc.items()},
        "test_metrics_at_0.5": mean_metrics("test"),
        "test_metrics_at_youden": mean_metrics("test_youden"),
        "params_median": {m: float(np.median([r["final"][m]["params"] for r in runs])) for m in METHODS},
        "best_search_fitness": {m: stats.describe(v) for m, v in search_best.items()},
        **tests,
        "best_ga_architectures": {r["seed"]: describe(r["final"]["ga"]["arch"]) for r in runs},
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"\nTest AUC over seeds (mean +/- std), {RESULTS.name}:")
    for m in METHODS:
        d = summary["test_auc"][m]
        print(f"  {m:10s} {d['mean']:.4f} +/- {d['std']:.4f}  (n={d['n']})")
    for k in valid:
        print(f"  {k}: p={tests[k]['p']:.4f}  p_holm={tests[k]['p_holm']:.4f}  r={tests[k]['effect_r']:+.2f}")


def main():
    global RESULTS
    args = parse_args()
    if args.quick:  # keep smoke-test output apart, so a full run never skips seeds because of it
        RESULTS = ROOT / "results_quick"
    elif args.tag:
        RESULTS = ROOT / f"results_{args.tag}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}, image size: {args.size}")
    RESULTS.mkdir(exist_ok=True)
    data = load_pneumonia(device, args.size)
    for seed in args.seeds:
        path = RESULTS / f"seed_{seed}.json"
        if path.exists() and not args.force:
            saved = json.loads(path.read_text(encoding="utf-8"))
            check_same_experiment(saved["args"], args, path)
            if all(m in saved["final"] for m in METHODS):
                print(f"[seed {seed}] already done, skipping (use --force to recompute)")
            else:
                refinalize(saved, path, data, args)
            continue
        run_seed(seed, data, args, device)
    summarise()


if __name__ == "__main__":
    main()
