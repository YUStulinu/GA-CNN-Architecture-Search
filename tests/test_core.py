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
