"""Genetic algorithm over integer chromosomes (operators from courses 6-7).

- parent selection: tournament (k)
- recombination: uniform crossover (pc)
- mutation: per gene with probability pm, either creep (+/-1) or random resetting
- survivor selection: generational replacement with elitism
- stopping: generation budget or stagnation for `stall` generations
"""
import numpy as np

from .genome import GENE_SIZES, GENOME_LEN, decode, phenotype_key, random_genome


class CachedEvaluator:
    """Wraps fitness(arch) -> dict; trains each distinct architecture only once.

    `records` keeps every distinct evaluation in order, so the number of real
    trainings (the search budget) is len(records).
    """

    def __init__(self, fitness_fn):
        self.fitness_fn = fitness_fn
        self.cache = {}
        self.records = []

    @property
    def n_evals(self):
        return len(self.records)

    def __call__(self, genome):
        key = phenotype_key(genome)
        if key not in self.cache:
            arch = decode(genome)
            result = self.fitness_fn(arch)
            self.cache[key] = result["fitness"]
            self.records.append({"eval": self.n_evals, "genome": [int(g) for g in genome],
                                 "arch": arch, **result})
        return self.cache[key]


def tournament(pop, fits, k, rng):
    idx = rng.choice(len(pop), size=k, replace=False)
    return pop[max(idx, key=lambda i: fits[i])]


def uniform_crossover(a, b, rng):
    mask = rng.random(GENOME_LEN) < 0.5
    return np.where(mask, a, b), np.where(mask, b, a)


def mutate(genome, pm, rng):
    g = genome.copy()
    for i in np.flatnonzero(rng.random(GENOME_LEN) < pm):
        size = GENE_SIZES[i]
        if size > 2 and rng.random() < 0.5:  # creep: step to a neighbouring value
            step = rng.choice((-1, 1))
            g[i] = g[i] + step if 0 <= g[i] + step < size else g[i] - step
        else:  # random resetting to a different value
            g[i] = rng.choice([v for v in range(size) if v != g[i]])
    return g


def diversity(pop):
    """Mean normalised Hamming distance between all pairs of genotypes."""
    p = np.array(pop)
    n = len(p)
    d = sum((p[i] != p[j]).mean() for i in range(n) for j in range(i + 1, n))
    return float(d / (n * (n - 1) / 2))


def run_ga(evaluate, rng, pop_size=20, generations=15, pc=0.8, pm=None,
           k=3, elite=2, stall=5, log=print):
    pm = 1.0 / GENOME_LEN if pm is None else pm
    pop = [random_genome(rng) for _ in range(pop_size)]
    fits = [evaluate(g) for g in pop]
    history, best_so_far, stalled = [], -np.inf, 0

    for gen in range(generations + 1):
        best_i = int(np.argmax(fits))
        history.append({"generation": gen, "best": float(fits[best_i]),
                        "mean": float(np.mean(fits)), "diversity": diversity(pop),
                        "evals": evaluate.n_evals})
        log(f"  gen {gen:2d}  best={fits[best_i]:.4f}  mean={np.mean(fits):.4f}  "
            f"div={history[-1]['diversity']:.2f}  evals={evaluate.n_evals}")
        if fits[best_i] > best_so_far + 1e-9:
            best_so_far, stalled = fits[best_i], 0
        else:
            stalled += 1
        if gen == generations or stalled >= stall:
            break

        elites = [pop[i].copy() for i in np.argsort(fits)[::-1][:elite]]
        children = []
        while len(children) < pop_size - elite:
            a, b = tournament(pop, fits, k, rng), tournament(pop, fits, k, rng)
            if rng.random() < pc:
                a, b = uniform_crossover(a, b, rng)
            children += [mutate(a, pm, rng), mutate(b, pm, rng)]
        pop = elites + children[:pop_size - elite]
        fits = [evaluate(g) for g in pop]

    best_i = int(np.argmax(fits))
    return pop[best_i], history


def random_search(evaluate, rng, n_evals, log=print):
    """Baseline with the same budget: sample random genomes until `n_evals` distinct trainings."""
    best, best_fit = None, -np.inf
    while evaluate.n_evals < n_evals:
        g = random_genome(rng)
        f = evaluate(g)
        if f > best_fit:
            best, best_fit = g, f
    log(f"  random search: best={best_fit:.4f}  evals={evaluate.n_evals}")
    return best
