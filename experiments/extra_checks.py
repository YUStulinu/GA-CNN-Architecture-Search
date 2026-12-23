"""The separate checks quoted in the report (sections 4.5 and 4.11) and in the notebook (Parts 7, 11 and 14).

1. Selection overfitting: the winners of both searches of exp. 2 are scored again as in the search (3 epochs,
   validation log-loss), first with 4 other training seeds, then on 4 other sets of 524 validation images.
2. Ensemble members: the 5 networks of every GA ensemble of exp. 4 are retrained one by one.
3. Order of the runs: from which run does the mean test AUC stay within 0.001 of its final value, in random orders?

Run from the project folder, after the campaign (about 20 minutes on an RTX 2060):
    python experiments/extra_checks.py
Writes analysis/extra_checks.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

from compare_experiments import EXPERIMENTS, load

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import DATA_DIR, load_pneumonia  # noqa: E402
from src.train import fitness, predict_proba, train_model  # noqa: E402


def new_split(k, device):
    """Validation set k: 524 training images with the official class mix; the official validation images replace them."""
    z = np.load(DATA_DIR / "pneumoniamnist.npz")
    x, y, x_val, y_val = z["train_images"], z["train_labels"].ravel(), z["val_images"], z["val_labels"].ravel()
    rng = np.random.default_rng(500 + k)
    val = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:(y_val == c).sum()] for c in (0, 1)])
    rest = np.setdiff1d(np.arange(len(y)), val)
    sets = [(np.concatenate([x[rest], x_val]), np.concatenate([y[rest], y_val])), (x[val], y[val])]
    sets = [(torch.tensor(a, dtype=torch.float32).unsqueeze(1) / 255.0, torch.tensor(b, dtype=torch.float32))
            for a, b in sets]
    mean, std = sets[0][0].mean(), sets[0][0].std()
    return [(((a - mean) / std).to(device), b.to(device)) for a, b in sets]


def selection(data, device):
    runs, splits, out = load("results_logloss"), [new_split(k, device) for k in range(4)], {}
    for m in ("ga", "random"):
        winners = [(r["final"][m]["arch"], r["seed"]) for r in runs]
        out[m] = {
            "at_selection": [-max(x["fitness"] for x in r[f"{m}_records"]) for r in runs],
            "other_seeds": [[fitness(arch, data["train"], data["val"], 3, seed + 1000 * k, 0.0, "logloss")["val_logloss"]
                             for k in range(1, 5)] for arch, seed in winners],
            "other_images": [[fitness(arch, train, val, 3, seed, 0.0, "logloss")["val_logloss"]
                              for train, val in splits] for arch, seed in winners]}
    for case in ("at_selection", "other_seeds", "other_images"):
        ga, rs = (np.reshape(out[m][case], (len(runs), -1)).mean(axis=1) for m in ("ga", "random"))
        print(f"log-loss of the winners, {case}: GA {ga.mean():.4f}, random search {rs.mean():.4f}, "
              f"lead of the GA {(rs - ga).mean():.4f} (paired Wilcoxon p = {wilcoxon(rs, ga).pvalue:.5f})")
    return out


def ensemble_members(data):
    y, out = data["test"][1].cpu().numpy(), []
    for r in load("results_size"):
        epochs, patience = r["args"]["final_epochs"], r["args"]["patience"]
        probs = [predict_proba(train_model(arch, data["train"], data["val"], epochs, r["seed"], patience=patience)[0],
                               data["test"][0]) for arch in r["final"]["ga_ens"]["archs"]]
        wrong = [(p >= 0.5) != y for p in probs]
        out.append({"seed": r["seed"], "members_auc": [roc_auc_score(y, p) for p in probs],
                    "ensemble_auc": roc_auc_score(y, np.mean(probs, axis=0)),
                    "same_as_saved": bool(np.isclose(roc_auc_score(y, np.mean(probs, axis=0)),
                                                     r["final"]["ga_ens"]["test"]["auc"], atol=1e-6)),
                    "shared_errors": float(np.mean([(a & b).sum() / a.sum() for a in wrong for b in wrong
                                                    if a is not b]))})
    ens, members = np.array([o["ensemble_auc"] for o in out]), np.array([o["members_auc"] for o in out])
    print(f"GA ensembles of exp. 4: {sum(o['same_as_saved'] for o in out)} of {len(out)} reproduced; errors of a member "
          f"also made by another member (mean over pairs): {np.mean([o['shared_errors'] for o in out]):.0%}")
    print(f"  ensemble above the mean of its members in {(ens > members.mean(1)).sum()} runs "
          f"({(ens - members.mean(1)).mean():+.4f} AUC), above the best member in {(ens > members.max(1)).sum()}")
    return out


def order_of_runs(orders=20_000):
    rng, out = np.random.default_rng(0), {}
    for folder in EXPERIMENTS:
        for m in ("ga", "ga_ens"):
            auc = np.array([r["final"][m]["test"]["auc"] for r in load(folder)])
            n = len(auc)
            running = np.cumsum(rng.permuted(np.tile(auc, (orders, 1)), axis=1), axis=1) / np.arange(1, n + 1)
            far = np.abs(running - auc.mean()) > 0.001
            stays_from = np.where(far.any(axis=1), n + 1 - far[:, ::-1].argmax(axis=1), 1)  # the run after the last far one
            out[f"{folder}: {m}"] = round(float(stays_from.mean()), 1)
    print("mean within 0.001 AUC of its final value from run (average over random orders):", out)
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_pneumonia(device)
    results = {"order_of_runs": order_of_runs(), "selection": selection(data, device),
               "ensemble_members": ensemble_members(data)}
    (ROOT / "analysis" / "extra_checks.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
