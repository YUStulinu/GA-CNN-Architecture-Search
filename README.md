# Genetic Algorithm for Network Architecture

A genetic algorithm (GA) searches automatically for the architecture of a small convolutional network. The network classifies chest X-rays from **PneumoniaMNIST** as "normal" or "pneumonia".

The architecture found by the GA is compared with:
- a **random search with the same budget**;
- a **hand-designed network**;
- **ensembles** of the best 5 architectures found by each search method.

There are **5 experiments × 30 runs**, analysed statistically.

- **Full report:** [REPORT.md](REPORT.md), also as a Word document, [REPORT.docx](REPORT.docx).
- **Slides:** [PRESENTATION.pptx](PRESENTATION.pptx).
- **Notebook:** [GA_CNN_Architecture_Search.ipynb](GA_CNN_Architecture_Search.ipynb), with the information, the code and the charts of every part ([open it in Google Colab](https://colab.research.google.com/github/YUStulinu/GA-CNN-Architecture-Search/blob/main/GA_CNN_Architecture_Search.ipynb)).

University project for the course *Neural and Evolutionary Computing Models* (topic 48), Master's programme, University of Craiova.

## Results (5 experiments × 30 runs)

Test AUC, mean ± standard deviation:

| Experiment | GA | Random search | Hand-made network | GA ensemble | Random ensemble |
|---|---|---|---|---|---|
| 1. fitness = AUC | 0.9601 ± 0.0061 | 0.9618 ± 0.0060 | 0.9569 ± 0.0036 | 0.9634 ± 0.0040 | 0.9643 ± 0.0040 |
| 2. fitness = −log-loss | 0.9587 ± 0.0087 | 0.9592 ± 0.0070 | 0.9569 ± 0.0036 | 0.9630 ± 0.0045 | 0.9629 ± 0.0039 |
| 3. −log-loss, 3-fold CV | 0.9600 ± 0.0051 | 0.9581 ± 0.0070 | 0.9569 ± 0.0036 | 0.9619 ± 0.0039 | 0.9613 ± 0.0037 |
| 4. −log-loss + size penalty | 0.9607 ± 0.0045 | 0.9584 ± 0.0062 | 0.9569 ± 0.0036 | **0.9652 ± 0.0035** | 0.9640 ± 0.0029 |
| 5. as 4, at 64×64 | 0.9584 ± 0.0065 | 0.9543 ± 0.0097 | 0.9562 ± 0.0038 | 0.9617 ± 0.0030 | 0.9608 ± 0.0052 |

**In short** (the report has the details and the tests):
- The GA reaches a significantly better search fitness than random search, in every experiment (Holm p ≤ 0.016).
- On test, a single GA model does not differ significantly from random search.
- On test AUC, the GA ensemble beats the hand-made network everywhere (p < 0.0001), but does not differ significantly from the random ensemble.
- The size penalty gives networks ~4.5 times smaller (59 thousand parameters against 266 thousand), with no loss of AUC.
- 64×64 resolution does not help.
- The efficient number of runs is 15–26 per experiment, for the 15 of 25 comparisons that 30 runs can detect without the Holm correction.

![All experiments](figures_runs/experiments_overview.png)

## How it works

**The chromosome** has 16 integer genes (`src/genome.py`):
- the number of convolutional blocks (1–4);
- for each block: filters (8/16/32/64), filter size (3/5/7) and pooling (yes/no);
- dropout (0–0.5), neurons in the dense layer (32/64/128) and the learning rate.

The genes of inactive blocks are *latent*: they are not expressed, but they are inherited. Invalid architectures are repaired: at most 3 poolings are kept, at both resolutions.

**Fitness** (`src/train.py`) is computed after 3 training epochs and has four variants:
- validation AUC;
- −log-loss on validation;
- −log-loss with cross-validation;
- −log-loss − 0.01·log10(parameters).

The loss uses `pos_weight` for the class imbalance. Each distinct architecture is trained only once, thanks to a cache.

**The genetic algorithm** (`src/ga.py`) uses:
- tournament selection;
- uniform crossover;
- *creep* ±1 or random-reset mutation;
- elitism;
- stopping on the generation budget or on stagnation;
- a diversity measure (Hamming distance).

**The protocol** (`experiments/run_all.py`):
1. The GA searches for the architecture.
2. Random search gets exactly the same number of trainings.
3. Five models are fully retrained, with early stopping:
   - GA;
   - random search;
   - the hand-made network;
   - the GA ensemble (top 5);
   - the random ensemble (top 5).
4. The decision threshold is chosen on validation, with the Youden index.
5. The test set is used **only for the final models**.

**Statistics** (`src/stats.py`):
- Mann–Whitney for GA vs random search (unpaired);
- paired Wilcoxon (same seed);
- the Holm correction over the 6 tests of each experiment;
- effect size (rank-biserial correlation);
- bootstrap confidence intervals for AUC.

## Installation

Python 3.12 and PyTorch with CUDA (tested on an RTX 2060 with CUDA 12.6):

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

The data set (~4 MB at 28×28 and ~21 MB at 64×64) is downloaded into `data/` on the first run.

## Running

**In VS Code:** open the project folder, pick a configuration in **Run and Debug** (`Ctrl+Shift+D`) and press F5.

| Configuration | What it does |
|---|---|
| 1. Quick test run | a small run (~1 minute) to check that everything works |
| 2a–2e. Exp. 1–5 | the full experiments, 30 seeds each; finished seeds are skipped |
| 3 / 3b / 4. Make figures | the figures of one experiment |
| 5. Unit tests | the fast tests (pytest) |
| 6. Compare all experiments | the report's tables (`analysis/comparison.md`) and the overview figure |
| 7. Number-of-runs analysis | `analysis/runs_analysis.json` and `figures_runs/` |
| 8. Grad-CAM | `figures_<tag>/gradcam.png` |
| 9. Build report | `REPORT.md` → `REPORT.docx` |
| 10. Build presentation | `PRESENTATION.pptx` |
| 11. Extra checks | the separate checks quoted in the report and the notebook, ~20 minutes (`analysis/extra_checks.json`) |

**From the terminal**, the whole campaign (5 experiments × 30 seeds, ~2 days on an RTX 2060) runs with one command. It can be stopped and resumed, because finished seeds are skipped:

```powershell
powershell -ExecutionPolicy Bypass -File experiments\run_campaign.ps1
```

The analyses, after the campaign:

```powershell
.venv\Scripts\python.exe experiments\compare_experiments.py
.venv\Scripts\python.exe experiments\runs_analysis.py
.venv\Scripts\python.exe experiments\extra_checks.py
.venv\Scripts\python.exe experiments\gradcam.py --tag size
.venv\Scripts\python.exe experiments\gradcam.py --tag size64
.venv\Scripts\python.exe experiments\md_to_docx.py REPORT.md REPORT.docx
.venv\Scripts\python.exe experiments\make_slides.py
```

A single experiment, or the tests:

```powershell
.venv\Scripts\python.exe experiments\run_all.py --quick
.venv\Scripts\python.exe experiments\run_all.py --seeds 0 1 2 --fitness logloss --size-penalty 0.01 --tag size
.venv\Scripts\python.exe experiments\make_figures.py --tag size
.venv\Scripts\python.exe -m pytest tests -q
```

Options of `run_all.py`:

| Option | Default | What it does |
|---|---|---|
| `--seeds` | 0…9 | the independent runs (the campaign uses 0…29) |
| `--size` | 28 | image resolution: 28 or 64 |
| `--pop` / `--gens` | 20 / 15 | population size / maximum number of generations |
| `--pc` / `--pm` | 0.8 / 1/L | crossover probability / per-gene mutation probability |
| `--k` / `--elite` | 3 / 2 | tournament size / individuals copied unchanged |
| `--stall` | 5 | stop after this many generations without improvement |
| `--search-epochs` | 3 | training epochs for each fitness evaluation |
| `--fitness` | `auc` | `auc` = validation AUC; `logloss` = minus validation log-loss |
| `--cv-folds` | 0 | if > 1, fitness is the mean over a stratified cross-validation on the training set only |
| `--size-penalty` | 0 | λ in `score − λ·log10(parameters)`, favours small networks |
| `--ensemble` | 5 | how many distinct architectures go into the ensembles |
| `--final-epochs` / `--patience` | 30 / 5 | final retraining, with early stopping |
| `--tag` | — | writes to `results_<tag>/`; the figures go to `figures_<tag>/` |
| `--force` | — | recompute seeds that are already finished |

## Outputs

- **`results*/seed_N.json`**, for each run:
  - the GA history per generation;
  - every architecture evaluated;
  - the final models, with test metrics at threshold 0.5 and at the Youden threshold.
- **`results*/test_proba_seed_N.npz`**: the test probabilities of the 5 final models.
- **`results*/summary.json`**: the means and statistical tests of one experiment.
- **`figures*/`**: the figures of one experiment: convergence, GA vs random search, diversity, network size vs performance, test AUC boxplot, ROC and confusion matrix, and Grad-CAM (for `size` and `size64`).
- **`analysis/comparison.md`**: the comparison tables used in the report.
- **`analysis/runs_analysis.json`** and **`figures_runs/`**: the number-of-runs analysis.
- **`analysis/extra_checks.json`**: the winners of exp. 2 scored again, the members of the GA ensembles of exp. 4, and the running mean over random orders of the runs.

The folders map to the experiments as follows: `results` = exp. 1, `results_logloss` = exp. 2, `results_cv` = exp. 3, `results_size` = exp. 4, `results_size64` = exp. 5.

## Structure

```
├── src/
│   ├── genome.py     chromosome, decoding, repair, the hand-made network
│   ├── model.py      CNN built from the architecture (28×28 or 64×64)
│   ├── data.py       PneumoniaMNIST
│   ├── train.py      training, early stopping, metrics, fitness, Youden threshold
│   ├── ga.py         the genetic algorithm, cache, random search
│   └── stats.py      Mann–Whitney, Wilcoxon, Holm, effect size, bootstrap
├── experiments/
│   ├── run_all.py             one experiment
│   ├── run_campaign.ps1       the whole campaign (5 × 30)
│   ├── make_figures.py        the figures of one experiment
│   ├── compare_experiments.py comparison between experiments
│   ├── runs_analysis.py       how many runs are needed
│   ├── extra_checks.py        separate checks quoted in the report and the notebook
│   ├── gradcam.py             Grad-CAM maps
│   ├── md_to_docx.py          the report as a Word document
│   └── make_slides.py         the slides
├── tests/test_core.py
├── REPORT.md / REPORT.docx / PRESENTATION.pptx
├── GA_CNN_Architecture_Search.ipynb
└── .vscode/          interpreter, run configurations, tests
```

## Data

PneumoniaMNIST is part of MedMNIST v2 (Yang et al., *Scientific Data* 10, 41, 2023), derived from Kermany et al. (*Cell* 172(5), 2018). It is downloaded by the `medmnist` package and is not included in this repository.

---

[Commit history](https://github.com/YUStulinu/GA-CNN-Architecture-Search/commits/main/) · [Contributors](https://github.com/YUStulinu/GA-CNN-Architecture-Search/graphs/contributors)

## License

The code is MIT ([LICENSE](LICENSE)). Libraries, data, pictures and other files made by others keep their own licenses.
