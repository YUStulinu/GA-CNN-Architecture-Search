"""Fast checks of the genome, model and GA logic (no dataset needed)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ga import CachedEvaluator, mutate, random_search, run_ga, uniform_crossover  # noqa: E402
from src.genome import (GENE_SIZES, GENOME_LEN, HANDMADE, MAX_POOLS, decode,  # noqa: E402
                        phenotype_key, random_genome)
from src.model import build_cnn  # noqa: E402
from src.stats import bootstrap_auc_ci  # noqa: E402


def test_random_genomes_decode_to_valid_networks():
    rng = np.random.default_rng(0)
    for _ in range(200):
        arch = decode(random_genome(rng))
        assert 1 <= len(arch["blocks"]) <= 4
        assert sum(b["pool"] for b in arch["blocks"]) <= MAX_POOLS
    for arch in (decode(random_genome(rng)), HANDMADE):
        out = build_cnn(arch)(torch.randn(5, 1, 28, 28))
        assert out.shape == (5, 1)


def test_too_many_pools_are_repaired():
    g = np.zeros(GENOME_LEN, dtype=int)
    g[0] = 3  # 4 blocks
    for i in range(4):
        g[3 + 3 * i] = 1  # pool on in every block
    assert sum(b["pool"] for b in decode(g)["blocks"]) == MAX_POOLS
    build_cnn(decode(g))(torch.randn(1, 1, 28, 28))


def test_latent_genes_do_not_change_the_phenotype():
    g = np.zeros(GENOME_LEN, dtype=int)  # 1 block
    h = g.copy()
    h[4:7] = [3, 2, 1]  # change genes of block 2, which is not expressed
    assert phenotype_key(g) == phenotype_key(h)


def test_operators_keep_genes_in_range():
    rng = np.random.default_rng(1)
    for _ in range(500):
        a, b = random_genome(rng), random_genome(rng)
        c, d = uniform_crossover(a, b, rng)
        # each child gene comes from one parent, and the two children are complementary
        assert np.all((c == a) | (c == b)) and np.all(np.where(c == a, d == b, d == a))
        m = mutate(c, pm=0.5, rng=rng)
        assert np.all((0 <= m) & (m < GENE_SIZES))


def test_ga_beats_random_search_on_a_toy_fitness():
    # OneMax-like target (course 6): fitness = share of genes at their maximum value.
    target = GENE_SIZES - 1

    class ToyEvaluator:  # same interface run_ga uses: call + n_evals
        n_evals = 0

        def __call__(self, g):
            self.n_evals += 1
            return float((g == target).mean())

    def run(seed):
        ev = ToyEvaluator()
        _, hist = run_ga(ev, np.random.default_rng(seed), pop_size=30, generations=40,
                         stall=99, log=lambda *_: None)
        return hist[-1]["best"], ev.n_evals

    ga_scores, budgets = zip(*(run(s) for s in range(5)))
    rs_scores = []
    for s in range(5):
        rng = np.random.default_rng(100 + s)
        rs_scores.append(max(float((random_genome(rng) == target).mean()) for _ in range(budgets[s])))
    assert np.mean(ga_scores) > np.mean(rs_scores)


def test_cache_trains_each_architecture_once():
    calls = []
    ev = CachedEvaluator(lambda arch: calls.append(1) or {"fitness": 1.0, "val_auc": 1.0, "params": 1})
    g = random_genome(np.random.default_rng(2))
    ev(g); ev(g.copy())
    assert len(calls) == 1 and ev.n_evals == 1
    random_search(ev, np.random.default_rng(3), 5, log=lambda *_: None)
    assert ev.n_evals == 5


def test_networks_also_build_at_64x64():
    rng = np.random.default_rng(5)
    for arch in [decode(random_genome(rng)) for _ in range(20)] + [HANDMADE]:
        assert build_cnn(arch, img_size=64)(torch.randn(2, 1, 64, 64)).shape == (2, 1)


def test_youden_threshold_separates_perfectly_separable_scores():
    from src.train import youden_threshold
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    t = youden_threshold(y, p)
    assert np.all((p >= t) == (y == 1))


def test_holm_and_effect_sizes():
    from src.stats import holm, mann_whitney, wilcoxon_paired
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert mann_whitney([5, 6, 7], [1, 2, 3])["effect_r"] == 1.0  # every a beats every b
    assert wilcoxon_paired([2, 3, 4, 5], [1, 1, 1, 1])["effect_r"] == 1.0


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 300)
    p = np.clip(y * 0.6 + rng.random(300) * 0.5, 0, 1)
    lo, hi = bootstrap_auc_ci(y, p, n_boot=300)
    from sklearn.metrics import roc_auc_score
    assert lo <= roc_auc_score(y, p) <= hi


def test_searches_return_their_best_and_the_ga_stops_on_stagnation():
    def score(arch):  # any cheap score of the architecture
        return {"fitness": sum(b["filters"] * b["kernel"] for b in arch["blocks"]) * arch["dropout"] + arch["dense"]}

    ga, rs = CachedEvaluator(score), CachedEvaluator(score)
    best_ga, history = run_ga(ga, np.random.default_rng(0), log=lambda *_: None)
    best_rs = random_search(rs, np.random.default_rng(1), ga.n_evals, log=lambda *_: None)
    for ev, best in ((ga, best_ga), (rs, best_rs)):
        assert ev(best) == max(r["fitness"] for r in ev.records)
        assert len({phenotype_key(r["genome"]) for r in ev.records}) == ev.n_evals  # one training per architecture
    bests = [h["best"] for h in history]
    assert bests == sorted(bests)  # elitism: the best never gets worse
    _, history = run_ga(CachedEvaluator(lambda arch: {"fitness": 1.0}), np.random.default_rng(0), stall=3,
                        log=lambda *_: None)
    assert len(history) == 4  # generation 0 + 3 generations without improvement
    no_elite = CachedEvaluator(score)  # without elitism the last population can miss the best (it does for this seed)
    best, _ = run_ga(no_elite, np.random.default_rng(3), elite=0, log=lambda *_: None)
    assert no_elite(best) == max(r["fitness"] for r in no_elite.records)
    child, _ = uniform_crossover(np.zeros(GENOME_LEN), np.ones(GENOME_LEN), np.random.default_rng(0))
    assert 0 < child.sum() < GENOME_LEN  # genes from both parents


def test_fitness_formula_metrics_and_early_stopping(monkeypatch):
    from sklearn.metrics import roc_auc_score
    from src.train import _fitness_result, metrics, predict_proba, train_model
    # score - lambda * log10(parameters); the log-loss enters with a minus sign
    assert np.isclose(_fitness_result(0.9, 0.2, 1000, 0.01, "auc")["fitness"], 0.9 - 0.03)
    assert np.isclose(_fitness_result(0.9, 0.2, 1000, 0.01, "logloss")["fitness"], -0.2 - 0.03)
    m = metrics([0, 0, 0, 1, 1], np.array([0.1, 0.2, 0.5, 0.9, 0.4]))  # a probability of 0.5 counts as pneumonia
    assert np.isclose(m["sensitivity"], 1 / 2) and np.isclose(m["specificity"], 2 / 3)
    # the returned AUC belongs to the returned weights: best epoch with patience, last epoch without
    x, y = torch.randn(96, 1, 28, 28, generator=torch.Generator().manual_seed(0)), torch.arange(96) % 2.0
    arch = decode(np.zeros(GENOME_LEN, dtype=int))  # the smallest network
    for patience in (4, None):
        model, auc = train_model(arch, (x[:64], y[:64]), (x[64:], y[64:]), epochs=4, seed=0, patience=patience)
        assert roc_auc_score(y[64:], predict_proba(model, x[64:])) == auc
    aucs = iter([0.6, 0.8, 0.7, 0.8, 0.75, 0.9])  # best at epoch 2, then 3 epochs without improvement
    monkeypatch.setattr("src.train.roc_auc_score", lambda *_: next(aucs))
    _, auc = train_model(arch, (x[:64], y[:64]), (x[64:], y[64:]), epochs=6, seed=0, patience=3)
    assert auc == 0.8 and next(aucs) == 0.9  # stopped after epoch 5: epoch 6 never ran


def test_one_run_follows_the_protocol(tmp_path, monkeypatch):
    """Equal budgets, top-5 distinct ensembles, threshold from validation. Training is replaced by fixed predictions."""
    import json
    from zlib import crc32
    from experiments import run_all
    from src.genome import describe
    from src.train import youden_threshold

    def preds(arch):  # row 0: validation, row 1: test
        return np.random.default_rng(crc32(describe(arch).encode())).random((2, 40))

    y = np.random.default_rng(0).integers(0, 2, (2, 40))
    data = {"train": (None, None), "val": (0, torch.tensor(y[0])), "test": (1, torch.tensor(y[1]))}
    monkeypatch.setattr(run_all, "RESULTS", tmp_path)
    monkeypatch.setattr(run_all, "fitness", lambda arch, *a: {"fitness": preds(arch)[0, 0]})
    monkeypatch.setattr(run_all, "train_model", lambda arch, *a, **k: (arch, None))
    monkeypatch.setattr(run_all, "predict_proba", lambda arch, split: preds(arch)[split])
    monkeypatch.setattr(run_all, "count_params", lambda arch: 1)
    monkeypatch.setattr(run_all.stats, "bootstrap_auc_ci", lambda *a, **k: (0.0, 1.0))  # slow, tested above
    monkeypatch.setattr(sys, "argv", ["run_all.py", "--gens", "3"])
    run_all.run_seed(0, data, run_all.parse_args(), "cpu")

    out = json.loads((tmp_path / "seed_0.json").read_text(encoding="utf-8"))
    assert len(out["ga_records"]) == len(out["random_records"])
    for m in ("ga", "random"):
        top5 = [r["arch"] for r in sorted(out[f"{m}_records"], key=lambda r: -r["fitness"])[:5]]
        ens = out["final"][f"{m}_ens"]
        assert out["final"][m]["arch"] == top5[0] and ens["archs"] == top5
        p_val, p_test = np.mean([preds(a) for a in top5], axis=0)
        assert np.isclose(ens["threshold"], youden_threshold(y[0], p_val))
        assert not np.isclose(ens["threshold"], youden_threshold(y[1], p_test))  # test labels play no part
        assert np.allclose(np.load(tmp_path / "test_proba_seed_0.npz")[f"{m}_ens"], p_test)
