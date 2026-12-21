"""Integer chromosome that encodes a small CNN architecture.

Layout (16 genes, each an index into its value list):
    [n_blocks, (filters, kernel, pool) x MAX_BLOCKS, dropout, dense, lr]

Genes of blocks beyond n_blocks are latent: not expressed, but inherited,
so a later mutation of n_blocks can switch them back on.
"""
import numpy as np

MAX_BLOCKS = 4
N_BLOCKS = (1, 2, 3, 4)
FILTERS = (8, 16, 32, 64)
KERNELS = (3, 5, 7)
POOL = (False, True)
DROPOUT = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
DENSE = (32, 64, 128)
LR = (1e-4, 3e-4, 1e-3, 3e-3)
# 28 -> 14 -> 7 -> 3; a 4th pool would leave a 1x1 map. Kept at 64x64 too, so both
# resolutions search exactly the same space.
MAX_POOLS = 3

GENE_SIZES = np.array(
    [len(N_BLOCKS)]
    + [len(FILTERS), len(KERNELS), len(POOL)] * MAX_BLOCKS
    + [len(DROPOUT), len(DENSE), len(LR)]
)
GENOME_LEN = len(GENE_SIZES)


def random_genome(rng):
    return rng.integers(0, GENE_SIZES)


def decode(genome):
    """Genotype -> phenotype (architecture dict), repairing invalid choices."""
    g = [int(x) for x in genome]
    n = N_BLOCKS[g[0]]
    blocks, pools = [], 0
    for i in range(n):
        f, k, p = g[1 + 3 * i: 4 + 3 * i]
        pool = POOL[p] and pools < MAX_POOLS  # repair: drop pools past the limit
        pools += pool
        blocks.append({"filters": FILTERS[f], "kernel": KERNELS[k], "pool": pool})
    tail = 1 + 3 * MAX_BLOCKS
    return {
        "blocks": blocks,
        "dropout": DROPOUT[g[tail]],
        "dense": DENSE[g[tail + 1]],
        "lr": LR[g[tail + 2]],
    }


def phenotype_key(genome):
    """Hashable key of the expressed architecture: latent genes do not change it."""
    a = decode(genome)
    return (
        tuple((b["filters"], b["kernel"], b["pool"]) for b in a["blocks"]),
        a["dropout"], a["dense"], a["lr"],
    )


def describe(arch):
    body = " -> ".join(
        f"conv{b['kernel']}x{b['kernel']}({b['filters']}){'+pool' if b['pool'] else ''}"
        for b in arch["blocks"]
    )
    return f"{body} -> dense({arch['dense']}) dropout={arch['dropout']} lr={arch['lr']}"


# Hand-designed baseline: the "classic" small CNN a person would write first.
HANDMADE = {
    "blocks": [{"filters": 32, "kernel": 3, "pool": True},
               {"filters": 64, "kernel": 3, "pool": True}],
    "dropout": 0.3, "dense": 64, "lr": 1e-3,
}
