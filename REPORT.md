# Genetic Algorithm for Network Architecture

### Automatic architecture search for a convolutional network that detects pneumonia (PneumoniaMNIST)

*Project for the course Neural and Evolutionary Computing Models (Prof. Smaranda Belciug), topic 48. Master's programme MMIA, University of Craiova.*

---

## Abstract

A genetic algorithm (GA) chooses the architecture of a convolutional neural network (CNN) that classifies chest X-rays from PneumoniaMNIST as "normal" or "pneumonia". The GA decides the number of convolutional layers, the number and size of the filters, pooling, dropout, the dense layer and the learning rate.

The GA is compared with three baselines:
- a **random search with exactly the same budget** of trainings;
- a **hand-designed network**;
- **ensembles** of the best 5 architectures found by each search method.

We ran **5 experiments × 30 independent runs** (150 runs, each with one GA search and one random search; ~73,000 trained networks in total, counting the 3 folds of exp. 3 separately): four fitness variants at 28×28 pixels and one variant at 64×64 pixels. The results are tested statistically with Mann–Whitney, Wilcoxon, the Holm correction and effect sizes. Separately, we analysed how many runs each case actually needs.

**Main results:**
1. **The GA is a better optimizer than random search.** In all 5 experiments it reaches a significantly better value of the search criterion (Holm-adjusted p between 0.001 and 0.016, effect r = 0.43–0.56).
2. **On the test set, the gain of a single model is small.** The GA does not beat random search significantly on test in any experiment. The differences (at most 0.004 AUC) are smaller than the standard deviation of a single model between runs (0.0045–0.0097).
3. **The ensemble of the best 5 GA architectures gives the best result:** test AUC **0.9652 ± 0.0035** (exp. 4). On AUC it beats the hand-made network in all experiments (p < 0.0001, r = 0.85–0.98) and a single GA model in 4 of 5 experiments, but it does not differ significantly from the random-search ensemble.
4. **The size penalty finds networks ~4.5 times smaller with no loss of performance.** The median is 59 thousand parameters, against 266 thousand without the penalty (p < 0.0001), and 27 of 30 networks are smaller than the hand-made network. It is also the only variant in which a single GA model significantly beats the hand-made network (Holm p = 0.002).
5. **64×64 resolution does not help:** every method is slightly weaker than at 28×28, and computing takes ~7 times longer.
6. **The decision threshold chosen on validation (Youden index)** raises balanced accuracy by 1–4 percentage points on average at 28×28, with no new model.
7. **The efficient number of runs is 15–26, depending on the experiment.** For 80% power, the comparison of the GA ensemble with the hand-made network needs 7–10 runs and the search comparison needs 14–25. The GA vs random search differences on test (at most 0.004 AUC) would need 62–3271 runs. The 30 runs are enough for 15 of the 25 comparisons, for tests without the Holm correction (section 4.11).

---

## 1. Introduction

Designing a neural network involves many choices (how many layers, how many filters, which regularization, which learning rate) that are usually made by trial and error. *Neuroevolution* automates these choices: an evolutionary algorithm [1, 4] explores the space of architectures and keeps the variants that perform better [5, 6].

The project has three goals:
1. **Implement a complete GA** for CNN architecture search: encoding, selection, crossover, mutation, elitism and a stopping criterion.
2. **A sound evaluation:**
   - comparison with baselines at an **equal budget**;
   - the test set used **only for the final models**;
   - **30** independent **runs**;
   - statistical tests with a correction for multiple comparisons;
   - an analysis of the number of runs needed.
3. **Analyse what makes the search succeed:** the fitness function, selection overfitting, the trade-off between network size and performance, ensembles, the decision threshold, image resolution and the image regions the network relies on (Grad-CAM).

## 2. Data

**PneumoniaMNIST** (MedMNIST v2 [2]) contains grayscale paediatric chest X-rays [3], with the official split:

| Set | Images | Pneumonia | Normal |
|---|---|---|---|
| Training | 4708 | 3494 (74%) | 1214 |
| Validation | 524 | 389 (74%) | 135 |
| Test | 624 | 390 (62.5%) | 234 |

Experiments 1–4 use the images at **28×28** pixels and experiment 5 at **64×64** pixels (MedMNIST+). Images are normalized with the mean and standard deviation of the training set.

The set is **imbalanced**, and **the class distribution differs on test**: the share of normal cases is larger. Therefore:
- the loss is weighted with `pos_weight` = no. of negatives / no. of positives;
- the main metric is **AUC**, which does not depend on the decision threshold;
- balanced accuracy, F1, sensitivity and specificity are also reported, at threshold 0.5 and at the threshold chosen on validation (section 3.4).

## 3. Method

### 3.1 Encoding (the chromosome)

The chromosome has **16 integer genes**:

| Gene | Possible values |
|---|---|
| number of convolutional blocks | 1, 2, 3, 4 |
| for each block (×4): filters | 8, 16, 32, 64 |
| for each block (×4): filter size | 3, 5, 7 |
| for each block (×4): 2×2 max-pooling | yes / no |
| dropout | 0.0 … 0.5 (step 0.1) |
| neurons in the dense layer | 32, 64, 128 |
| learning rate (Adam) | 1e-4, 3e-4, 1e-3, 3e-3 |

The search space has 4·(4·3·2)⁴·6·3·4 ≈ 9.6·10⁷ chromosomes.

- **Phenotype.** Each active block is `Conv2d (padding k//2) → BatchNorm → ReLU → (MaxPool 2×2)`, followed by `Flatten → Dense → ReLU → Dropout → output (1 neuron)`.
- **Latent genes.** The genes of inactive blocks are not expressed, but they are inherited. A mutation that increases the number of blocks can reactivate a "hidden" block.
- **Repair.** At most 3 pooling operations are kept and the extra ones are removed at decoding, so every chromosome is valid. The limit is the same at 64×64, so both resolutions search the same space.

### 3.2 Fitness function

Each architecture is trained for **3 epochs** (Adam, batch of 128) and evaluated on validation. The variants tested:

| Exp. | Resolution | Fitness |
|---|---|---|
| 1 | 28×28 | validation AUC |
| 2 | 28×28 | −log-loss on validation (without class weights) |
| 3 | 28×28 | −log-loss, mean over a stratified 3-fold cross-validation computed *on the training set only* |
| 4 | 28×28 | −log-loss on validation − λ·log₁₀(no. of parameters), with λ = 0.01 |
| 5 | 64×64 | same as exp. 4 |

Architectures with the same phenotype are not retrained: the result comes from a cache. The search budget is therefore measured in **distinct trainings**. All evaluations in a run use the same seed, and cuDNN runs in deterministic mode. On the same computer, the same seed thus gives exactly the same result, and the GA and random search are compared under the same conditions. On another computer the rounding can differ, so the results of a run can change slightly.

### 3.3 The genetic algorithm

The operators follow the standard GA design [1, 4]:

| Parameter | Value |
|---|---|
| population size | 20 |
| maximum number of generations | 15 |
| selection | tournament, k = 3 |
| crossover | uniform, p_c = 0.8 |
| mutation | per gene, p_m = 1/L = 1/16: *creep* ±1 (ordered genes) or random reset |
| elitism | 2 individuals |
| stopping | 15 generations or 5 generations without improvement |

Population diversity is measured in every generation, as the mean normalized Hamming distance between chromosomes.

### 3.4 Experimental protocol

For each run (seed 0…29) of each experiment:

1. **The GA searches** for the architecture and uses N distinct trainings.
2. **Random search** [15] gets **exactly the same N trainings**.
3. **The final models are fully retrained**, for at most 30 epochs with early stopping on validation AUC (patience 5). Each distinct architecture is trained only once. The final models are:
   - the best GA architecture;
   - the best random-search architecture;
   - **the hand-made network**: `conv3×3(32)+pool → conv3×3(64)+pool → dense(64)`, dropout 0.3, lr 1e-3 (~220 thousand parameters at 28×28);
   - **the GA ensemble** and **the random ensemble** [16]: the mean probability of the best 5 *distinct* architectures found by that method.
4. **The decision threshold** is chosen for each model on the validation set, as the threshold that maximizes the **Youden index** J = sensitivity + specificity − 1 [10].
5. **The test set is used only at the end**, for the 5 final models. Metrics are reported at threshold 0.5 and at the Youden threshold, plus a 95% bootstrap confidence interval for AUC (2000 resamples).

A campaign that stops can be resumed: finished runs are skipped. The first 10 runs of experiments 1–4 were completed with the ensembles and the Youden threshold by retraining only the final models, so for them the test set was evaluated a second time. The script used for this step, since removed from the project, checked that the AUC obtained the first time was reproduced exactly, and no run reported a difference.

### 3.5 Statistics

Comparisons are made over the 30 runs of each experiment, at α = 0.05:

| Comparison | Test | Reason |
|---|---|---|
| GA vs random search (search fitness and test AUC) | Mann–Whitney U [7] | each method has its own search |
| GA vs hand-made network; GA ensemble vs GA; GA ensemble vs hand-made network | paired Wilcoxon [8] | pairs from the same run: same training seed and batch order; the GA network is also one of the 5 members of the GA ensemble |
| GA ensemble vs random ensemble | Mann–Whitney U | each ensemble comes from its own search |
| the same method at 64×64 vs 28×28 | paired Wilcoxon | pairs by seed |

The 6 comparisons of one experiment form a family, and their p-values are adjusted with the **Holm method** [9], to control the type I error over several tests on the same data. With all 30 tests of Table 2 in a single family, two results would end just above the limit (p = 0.067): GA vs random search in the search of exp. 1, and the GA ensemble vs the GA in exp. 5.

The GA and random search share the training seed of each run, so their search results are positively correlated (Spearman 0.29–0.74). Mann–Whitney ignores this and is conservative here. The paired Wilcoxon test gives the same conclusions after Holm in all 5 experiments.

Besides p we report the **effect size**, as the rank-biserial correlation r ∈ [−1, 1]:
- for Mann–Whitney, r = 2U/(n₁n₂) − 1, equal to Cliff's delta;
- for Wilcoxon, r = (W⁺ − W⁻)/(W⁺ + W⁻) [11].

r > 0 means that the first method tends to have larger values.

### 3.6 How many runs are needed

For each experiment we analysed the effect of the number of runs n in three ways:

1. **Precision.** The half-width of the 95% t confidence interval for the mean test AUC. The number of runs for a target precision E is the smallest n with t₀.₉₇₅,ₙ₋₁·s/√n ≤ E, for E = 0.005, 0.002 and 0.001.
2. **Stability.** The running mean after the first n runs, and the first n from which the mean stays within ±0.001 of its final value.
3. **Statistical power.** n runs are drawn by bootstrap from the 30, with replacement (2000 repetitions for each n). Power is the share of samples in which the comparison is significant (p < 0.05). Both methods of a comparison are taken from the same runs (seeds), as in the experiment.

As a cross-check on the same runs, n for 80% power is also estimated analytically:
- Mann–Whitney: Noether's formula [12], N_total = (z₀.₉₇₅ + z₀.₈)² / (3(P − 0.5)²), with P = (r + 1)/2; each run gives one value per method, so n = N_total/2;
- Wilcoxon: the paired t-test formula, divided by the asymptotic relative efficiency 3/π.

Both estimates take the effects observed in these 30 runs as the true ones (post-hoc power). The numbers of runs are therefore planning guides, not additional evidence.

### 3.7 Grad-CAM

To see *where* the network looks, we use Grad-CAM [13] on the last convolutional layer (after ReLU), for the GA model of the run with the median AUC.

The model is retrained with the same seed, and the script checks that it gives exactly the same predictions as in the experiment. The maps are drawn for 2 examples of each category: true positive, true negative, false positive and false negative (at the Youden threshold).

### 3.8 Implementation

**Environment:** Python 3.12, PyTorch 2.14 (CUDA 12.6) on an NVIDIA RTX 2060 GPU (laptop, 115 W), plus medmnist 3.0.2, scipy, scikit-learn and matplotlib.

**The code** is organized in modules in `src/`:
- `genome`: the chromosome, decoding and repair;
- `model`: building the CNN from the architecture;
- `data`: loading PneumoniaMNIST;
- `train`: training, early stopping, metrics, fitness and the Youden threshold;
- `ga`: the GA, the cache and random search;
- `stats`: statistical tests, Holm, effect sizes and the bootstrap.

**The scripts** are in `experiments/`:
- `run_all.py` runs one experiment;
- `run_campaign.ps1` runs the whole campaign;
- `make_figures.py`, `compare_experiments.py`, `runs_analysis.py`, `gradcam.py` and `extra_checks.py` produce the analyses and figures.

**The notebook** `GA_CNN_Architecture_Search.ipynb` goes through the project part by part: information, code, charts and interpretation. It runs in Google Colab or VS Code and reads the saved results.

There are 13 unit tests (pytest). Every configuration can be run from VS Code.

**Compute time, median per run:**
- 28×28: ~6 minutes;
- with cross-validation: 16 minutes;
- at 64×64: 42 minutes.

All 150 runs took ~2 days of GPU time in total.

## 4. Results

### 4.1 Overall results

*Table 1. Test AUC, mean ± standard deviation over 30 runs, with the 95% confidence interval of the mean.*

| Experiment | GA | Random search | Hand-made network | GA ensemble | Random ensemble |
|---|---|---|---|---|---|
| 1. AUC | 0.9601 ± 0.0061<br>[0.9579, 0.9624] | 0.9618 ± 0.0060<br>[0.9595, 0.9640] | 0.9569 ± 0.0036<br>[0.9555, 0.9582] | 0.9634 ± 0.0040<br>[0.9619, 0.9649] | 0.9643 ± 0.0040<br>[0.9628, 0.9658] |
| 2. −log-loss | 0.9587 ± 0.0087<br>[0.9555, 0.9620] | 0.9592 ± 0.0070<br>[0.9565, 0.9618] | 0.9569 ± 0.0036<br>[0.9555, 0.9582] | 0.9630 ± 0.0045<br>[0.9613, 0.9646] | 0.9629 ± 0.0039<br>[0.9615, 0.9644] |
| 3. −log-loss, CV | 0.9600 ± 0.0051<br>[0.9581, 0.9620] | 0.9581 ± 0.0070<br>[0.9555, 0.9608] | 0.9569 ± 0.0036<br>[0.9555, 0.9582] | 0.9619 ± 0.0039<br>[0.9604, 0.9633] | 0.9613 ± 0.0037<br>[0.9599, 0.9626] |
| 4. −log-loss + size | 0.9607 ± 0.0045<br>[0.9591, 0.9624] | 0.9584 ± 0.0062<br>[0.9560, 0.9607] | 0.9569 ± 0.0036<br>[0.9555, 0.9582] | **0.9652 ± 0.0035**<br>[0.9639, 0.9666] | 0.9640 ± 0.0029<br>[0.9630, 0.9651] |
| 5. as 4, at 64×64 | 0.9584 ± 0.0065<br>[0.9560, 0.9609] | 0.9543 ± 0.0097<br>[0.9506, 0.9579] | 0.9562 ± 0.0038<br>[0.9548, 0.9576] | 0.9617 ± 0.0030<br>[0.9606, 0.9628] | 0.9608 ± 0.0052<br>[0.9588, 0.9628] |

The hand-made network gives exactly the same values in experiments 1–4. It does not depend on the search, and its training is deterministic for a given seed. The match confirms that the whole training pipeline is reproducible on the same computer.

![All experiments](figures_runs/experiments_overview.png)

*Figure 1. Test AUC (mean and 95% confidence interval) for every method and experiment.*

*Table 2. Statistical tests. In each cell: p; Holm-adjusted p; effect size r. In **bold**: significant after the Holm correction.*

| Experiment | GA vs random, search fitness (MW) | GA vs random, test (MW) | GA vs hand-made, test (W) | GA ensemble vs GA (W) | GA ensemble vs random ensemble (MW) | GA ensemble vs hand-made (W) |
|---|---|---|---|---|---|---|
| 1. AUC | **0.004; 0.016; +0.43** | 0.340; 0.681; −0.14 | 0.017; 0.052; +0.49 | **0.002; 0.008; +0.64** | 0.865; 0.865; −0.03 | **<0.001; <0.001; +0.96** |
| 2. −log-loss | **<0.001; 0.001; +0.56** | 0.796; 1.000; +0.04 | 0.164; 0.493; +0.29 | **0.002; 0.008; +0.63** | 0.673; 1.000; +0.06 | **<0.001; <0.001; +0.89** |
| 3. −log-loss, CV | **<0.001; 0.001; +0.56** | 0.193; 0.386; +0.20 | 0.031; 0.093; +0.45 | 0.021; 0.083; +0.48 | 0.610; 0.610; +0.08 | **<0.001; <0.001; +0.85** |
| 4. −log-loss + size | **<0.001; 0.002; +0.53** | 0.109; 0.217; +0.24 | **<0.001; 0.002; +0.68** | **<0.001; <0.001; +0.83** | 0.141; 0.217; +0.22 | **<0.001; <0.001; +0.98** |
| 5. 64×64 | **<0.001; 0.003; +0.52** | 0.054; 0.161; +0.29 | 0.177; 0.354; +0.29 | **0.004; 0.016; +0.59** | 0.569; 0.569; +0.09 | **<0.001; <0.001; +0.89** |

*Table 3. Search effort and network size, over 30 runs.*

| Experiment | Minutes per run | GA generations | Trainings per search | Final diversity | GA parameters | Random parameters | Runs where GA beats random on test |
|---|---|---|---|---|---|---|---|
| 1. AUC | 5.5 | 11.0 | 166 | 0.25 | 244 k | 108 k | 12 / 30 |
| 2. −log-loss | 5.9 | 11.5 | 170 | 0.23 | 266 k | 215 k | 16 / 30 |
| 3. −log-loss, CV | 16.0 | 11.4 | 166 | 0.23 | 441 k | 323 k | 16 / 30 |
| 4. −log-loss + size | 5.4 | 10.8 | 163 | 0.25 | **59 k** | 115 k | 20 / 30 |
| 5. 64×64 | 42.4 | 12.6 | 190 | 0.24 | 159 k | 168 k | 16 / 30 |

Generations, trainings and diversity are means; minutes and parameters are medians. For runs 0–9 of experiments 1–4, the minutes leave out the later retraining of the final models (0.7–1.7 minutes per run). The hand-made network has 220 thousand parameters at 28×28 and 1.07 million at 64×64.

### 4.2 Convergence and diversity

![GA convergence](figures_size/convergence.png)

*Figure 2. Fitness (−log-loss − 0.01·log₁₀(parameters); the axis label leaves out the penalty) of the best individual and population mean per generation (exp. 4, 30 runs; band = ±1 standard deviation). In Figures 2–5, a run that has stopped keeps its last value.*

![Diversity](figures_size/diversity.png)

*Figure 3. Population diversity (normalized Hamming distance), exp. 4.*

- The population mean rises quickly in the first 4–6 generations, then levels off.
- The best individual improves more slowly, and the search stops after 11–13 generations on average (106 of the 150 runs by the stall criterion, the others at the limit of 15).
- Diversity falls from ~0.67 to ~0.25: the population converges but does not collapse, so mutation keeps exploring.

### 4.3 GA vs random search at an equal budget

![GA vs random](figures_size/ga_vs_random.png)

*Figure 4. Best fitness found as a function of the number of trained networks (exp. 4, mean over 30 runs).*

**In the search**, the GA reaches a better fitness than random search with the same number of trainings, in all 5 experiments. The differences stay significant after the Holm correction (adjusted p 0.001–0.016) and have a medium-to-large effect (r = 0.43–0.56). The GA is therefore a more efficient optimizer of the criterion it is given.

**On test**, the advantage of a single GA model is no longer significant in any experiment. The mean difference is at most 0.004 AUC, and in exp. 1 and 2 it even favours random search (−0.0016 and −0.0004). Sections 4.4 and 4.5 discuss the possible causes.

### 4.4 The ceiling effect (exp. 1)

![Exp. 1 convergence](figures/convergence.png)

*Figure 5. Exp. 1: validation AUC is already ~0.996 in generation 0.*

With AUC as fitness, almost every architecture reaches AUC ≈ 0.99 on validation, and the differences between architectures are of the order of 0.001. The best of the first 20 architectures is already at ~0.996, so little room is left for the search, and exp. 1 has the smallest effect in the search (r = 0.43).

Log-loss (exp. 2–5) also accounts for the confidence of the predictions and is further from its ideal value (0); there the effect is r = 0.52–0.56.

### 4.5 Selection overfitting

Selection is made ~170 times on the same validation set of only 524 images and with the same training seed (one initialization and one batch order per run). The winner is chosen partly because it suits *that* set and *that* seed, so its score is too optimistic [14]. We checked this on the winners of exp. 2, retrained for the same 3 epochs (mean validation log-loss):
- score at selection: 0.0706 for the GA and 0.0763 for random search;
- with 4 other training seeds: 0.1124 and 0.1185;
- with 4 other sets of 524 validation images: 0.1277 and 0.1342.

The score at selection is too optimistic almost equally for both methods. The GA's mean lead stays at ~0.006, but it is no longer significant (Wilcoxon, p = 0.15 and 0.57). Selection overfitting is therefore real, but it does not explain on its own why the clear gain in the search (r = 0.56) is not seen on test (r = 0.04).

Another possible cause is the size of the gain. After full training, the GA leads random search on validation by only 0.0001–0.0004 AUC on average, far below the standard deviation on test (0.0045–0.0097).

Exp. 3 moves the evaluation to cross-validation on the training set (~1570 images per fold) and does not use the official validation set in the search (only for the early stopping and the threshold of the final models). The result:
- the GA's standard deviation is lower (0.0051 against 0.0087), but not significantly (Brown–Forsythe test, p = 0.10), and that of random search stays at 0.0070;
- the GA moves ahead of random search on test (0.9600 against 0.9581);
- the difference is still not significant, and a run takes ~3 times longer.

### 4.6 The size penalty (exp. 4)

![Size vs performance](figures_size/params_vs_auc.png)

*Figure 6. All architectures evaluated in exp. 4: number of parameters (log scale) against validation AUC, with the GA's Pareto front.*

With the term −0.01·log₁₀(parameters), the GA finds networks **~4.5 times smaller**: a median of **59 thousand** parameters, against 266 thousand in exp. 2 (paired Wilcoxon, p = 2·10⁻⁵, r = −0.95). In 27 of 30 runs the GA network is smaller than the hand-made network (220 thousand).

Test AUC does not drop (0.9607 against 0.9587 in exp. 2, p = 0.34). Exp. 4 is in fact the best experiment:
- the smallest standard deviation for a single GA model (± 0.0045);
- the only one in which a single GA model significantly beats the hand-made network (Holm p = 0.002, r = 0.68);
- the most runs in which the GA beats random search on test (20 of 30);
- the best ensemble (0.9652).

The penalty may act as **architecture-level regularization**: small networks have fewer ways to overfit the validation set. The Pareto front shows that networks with 10–30 thousand parameters already reach AUC ≈ 0.997 on validation.

For a single GA model, the 4 fitness variants at 28×28 do not differ significantly (paired Friedman test, p = 0.59). The advantage of exp. 4 is therefore mainly the network size, not AUC.

### 4.7 Ensembles

Averaging the probabilities of the best 5 distinct architectures is the most reliable way to gain performance [16]:
- **the GA ensemble beats a single GA model** in all experiments (+0.002…+0.005 AUC), significantly after Holm in 4 of 5 (r = 0.59–0.83);
- **on AUC it beats the hand-made network** in all experiments, with a very large effect (r = 0.85–0.98, p < 0.0001);
- **it varies less than a single GA model** in every experiment, for example ± 0.0035 against ± 0.0045 in exp. 4 and ± 0.0030 against ± 0.0065 at 64×64.

The GA and random ensembles do not differ significantly (Holm p ≥ 0.21). When 5 models are averaged, the GA's advantage in the search is diluted.

The cost is 5 final trainings instead of one and more parameters at inference (5–7 times for the GA ensemble, 6–12 times for the random one): 389 thousand (median) for the GA ensemble of exp. 4, against 1.2–2.8 million for the ensembles without the size penalty. The size penalty therefore also makes the GA ensemble the cheapest.

### 4.8 The decision threshold (Youden)

*Table 4. Balanced accuracy on test: threshold 0.5 → threshold chosen on validation (Youden).*

| Experiment | GA | Random search | Hand-made network | GA ensemble | Random ensemble |
|---|---|---|---|---|---|
| 1. AUC | 0.830 → 0.845 | 0.835 → 0.851 | 0.833 → 0.853 | 0.840 → 0.858 | 0.836 → 0.857 |
| 2. −log-loss | 0.829 → 0.850 | 0.831 → 0.843 | 0.833 → 0.853 | 0.832 → 0.861 | 0.837 → 0.861 |
| 3. −log-loss, CV | 0.827 → 0.851 | 0.825 → 0.855 | 0.833 → 0.853 | 0.838 → 0.853 | 0.837 → 0.858 |
| 4. −log-loss + size | 0.813 → 0.853 | 0.827 → 0.843 | 0.833 → 0.853 | 0.827 → 0.863 | 0.842 → 0.865 |
| 5. 64×64 | 0.817 → 0.840 | 0.815 → 0.844 | 0.833 → 0.854 | 0.821 → 0.834 | 0.831 → 0.830 |

At threshold 0.5, every model has **very high sensitivity** (~0.98–0.99) and **modest specificity** (~0.64–0.70). They rarely miss pneumonia, but they misclassify some of the normal cases. The cause is not the class ratio (26% normal in training/validation, 37.5% in test), because specificity does not depend on it. The normal X-rays of the test set get higher scores than those of the validation set (AUC ≈ 0.997 on validation, ≈ 0.96 on test).

The threshold chosen on validation (median between 0.5 and 0.8) raises balanced accuracy by **1–4 percentage points** on average at 28×28. For example, the GA ensemble of exp. 4 reaches:
- balanced accuracy 0.863;
- sensitivity 0.983;
- specificity 0.743;
- F1 0.920.

At 64×64 the gain is smaller for the GA (2.3 points against 4.0) and for the GA ensemble (1.3 against 3.6), and for the random ensemble it is zero. Validation has only 135 normal cases, so the threshold estimated on it is noisy.

On this metric the advantage over the hand-made network is not visible. At the Youden threshold, the GA ensemble does not differ significantly from it at 28×28 (0.853–0.863 against 0.853, paired Wilcoxon, p ≥ 0.13), and at 64×64 it is below it (0.834 against 0.854, p = 0.017 without correction). A single GA model does not exceed it on average in any experiment. The GA's gain is therefore in AUC, that is, in how the images are ranked, not in the decision with a single threshold.

![ROC and confusion matrix](figures_size/test_roc_confusion.png)

*Figure 7. Test ROC curves and the confusion matrix of the GA model at the Youden threshold (exp. 4, run 0).*

![Test boxplot](figures_size/test_auc_boxplot.png)

*Figure 8. Test AUC for the 5 methods, 30 runs (exp. 4).*

### 4.9 64×64 resolution (exp. 5)

*Table 5. Difference in test AUC 64×64 − 28×28, same settings as exp. 4, pairs by seed (Wilcoxon).*

| Method | Mean difference | p | r |
|---|---|---|---|
| GA | −0.0023 | 0.084 | −0.36 |
| Random search | −0.0041 | 0.032 | −0.45 |
| Hand-made network | −0.0007 | 0.34 | −0.20 |
| GA ensemble | −0.0035 | 0.0001 | −0.80 |
| Random ensemble | −0.0032 | 0.0035 | −0.60 |

The higher resolution **does not improve** the result. Every method is slightly weaker, and for the ensembles the difference is significant after Holm over the 5 methods (p = 0.0007 and 0.014; for random search 0.097). Likely reasons, not tested separately:
- **3 epochs in the search** are less representative for the larger networks at 64×64;
- **the dense layers are larger:** 3 poolings leave 8×8 feature maps (3×3 at 28×28), and the hand-made network, with only 2 poolings, keeps 16×16 maps (1.07 million parameters), so the networks overfit more easily;
- **the training set stays the same** (4708 images), although the models are larger.

Computing took ~7 times longer per run. The practical conclusion: for this problem, 28×28 is enough.

### 4.10 Grad-CAM

![Grad-CAM 28x28](figures_size/gradcam.png)

*Figure 9. Grad-CAM for the GA model of the run with the median AUC (exp. 4, 28×28, seed 5, threshold 0.82).*

![Grad-CAM 64x64](figures_size64/gradcam.png)

*Figure 10. Grad-CAM for the GA model of the run with the median AUC (exp. 5, 64×64, seed 24, threshold 0.48).*

In both cases the retrained model gave exactly the same predictions as in the experiment.

**At 28×28**, the activation is concentrated in the lower central area: the mediastinum, the heart and the diaphragm.
- In the two pneumonia images, the hot zone lies over the lower mediastinum, part of the heart and the diaphragm, and reaches the lung bases only partly.
- In correctly classified normal cases, the activation is weaker (maximum 0.02–0.03 before scaling for the two images shown, against 0.14–0.17 for the two pneumonia images) and moves to the bottom edge of the image, that is, the model finds little evidence of pneumonia.
- One of the two normal images and all four misclassified images also show strong activations in the upper corners, outside the lungs.

**At 64×64**, the maps are more diffuse. Part of the activation follows the lung fields and the ribs, but in all eight images shown the strongest point is in a corner of the image or next to it.

The low resolution allows only coarse localization, and the activations at the edges may point to cues unrelated to the disease, for example patient positioning or collimation. Grad-CAM therefore shows where the network looks, but it **does not prove** that it recognizes lung lesions. A model with an AUC of 0.96 can also use such shortcuts.

### 4.11 Number of runs

The analysis uses the 30 runs of each experiment and answers two questions: how many runs are needed for a precise mean, and how many for a comparison to be detected reliably.

**Precision of the mean.** The single models (GA and random search) have the largest variance, so they need the most runs. For the GA:

- for ±0.005 AUC, 6–15 runs are enough;
- for ±0.002 AUC, the GA needs 22–76 runs, but the GA ensemble needs only 11–22 and the hand-made network 15–17;
- for ±0.001 AUC, the GA would need 80–293 runs, which is impractical.

With 30 runs, the half-width of the confidence interval is 0.0017–0.0032 AUC for the GA and 0.0011–0.0017 for the GA ensemble.

**Stability of the mean.** The GA's running mean stays within ±0.001 of its final value from run 16–22 in exp. 1, 2, 3 and 5. In exp. 4 it stays there from run 3. For the GA ensemble the threshold is run 3–14. These run numbers depend on the order of the runs: over random orders, their average is 13–21 for the GA (13 in exp. 4) and 8–13 for the GA ensemble.

![Confidence interval half-width](figures_runs/ci_halfwidth_vs_runs.png)

*Figure 11. Half-width of the 95% confidence interval for the mean test AUC, as a function of the number of runs.*

**Power of the tests.** Table 6 gives the smallest n at which a comparison is significant (p < 0.05, uncorrected) in at least 80% of the bootstrap resamples. The n estimated with the analytical formula is in parentheses. The sixth comparison of Table 2, GA ensemble vs random ensemble, is not in the table: its power with 30 runs is at most about 0.3, and the formula asks for 106–7359 runs.

*Table 6. Number of runs for 80% power: bootstrap (formula). "> 30" = power does not reach 80% within the 30 runs.*

| Comparison | 1. AUC | 2. −log-loss | 3. CV | 4. + size | 5. 64×64 |
|---|---|---|---|---|---|
| GA vs random, search fitness | 25 (28) | 14 (17) | 15 (17) | 15 (19) | 15 (20) |
| GA ensemble vs hand-made network | 7 (4) | 10 (6) | 10 (9) | 7 (4) | 10 (7) |
| GA ensemble vs GA | 21 (22) | 23 (22) | > 30 (39) | 12 (9) | 26 (25) |
| GA vs hand-made network | > 30 (37) | > 30 (176) | > 30 (42) | 19 (17) | > 30 (107) |
| GA vs random, test AUC | > 30 (251) | > 30 (3271) | > 30 (136) | > 30 (90) | > 30 (62) |
| **Efficient number of runs** | **25** | **23** | **15** | **19** | **26** |

![Power as a function of the number of runs](figures_runs/power_vs_runs.png)

*Figure 12. Power estimated by bootstrap (2000 resamples with replacement for each n), for the five comparisons of Table 6, in every experiment.*

The bootstrap and the formula agree within a few runs. For very large effects the formula is too optimistic: with fewer than 6 pairs, the Wilcoxon test cannot reach p < 0.05.

**The efficient number of runs for each experiment** is the smallest n that reaches 80% power for every comparison that can reach it within 30 runs:

- **Exp. 1 (AUC): 25 runs.** The search comparison is the slowest, because of the ceiling effect.
- **Exp. 2 (−log-loss): 23 runs**, for the GA ensemble vs the GA.
- **Exp. 3 (cross-validation): 15 runs.** The GA ensemble vs the GA would need ~39 runs, that is ~10 hours of computing in total.
- **Exp. 4 (size penalty): 19 runs.** It is the only experiment in which the GA vs the hand-made network also reaches 80%. The cost is ~2 hours.
- **Exp. 5 (64×64): 26 runs**, that is ~18 hours of computing.

**The comparisons beyond 30 runs.** The comparisons marked "> 30" have effects of at most 0.004 AUC, below the standard deviation of a single GA or random-search model between runs (0.0045–0.0097). For the GA vs random search on test, the formula asks for 62–3271 runs. Such a small difference can become statistically "significant", but its practical importance is small. The same holds for the significant gain of a single GA model over the hand-made network in exp. 4, which is only 0.0039 AUC. Three of the others are close to the limit: GA vs hand-made network in exp. 1 and 3 (37 and 42 runs) and GA ensemble vs GA in exp. 3 (39 runs).

**Conclusion.** Without the Holm correction, the 30 runs are enough for 15 of the 25 comparisons, with a margin of 4–15 runs over the efficient number of the experiment; the other 10 would need more (Table 6). With the Holm correction used in Table 2, 11 of the 25 still reach 80% power with 30 runs; the search comparison of exp. 1 and the GA ensemble vs the GA in exp. 1, 2 and 5 fall to about 0.7–0.8. Exp. 4 has the best cost-to-information ratio: 19 runs of ~6 minutes each.

## 5. Discussion

- **The GA works as a search algorithm.** It converges clearly, its diversity falls in a controlled way, and at an equal budget it finds a better fitness than random search in all 5 experiments, with a medium-to-large effect.
- **The gain in the search does not transfer automatically to test.** On a problem where many architectures reach the ceiling (2 classes, small images), the mean differences on test between the GA and random search (at most 0.004 AUC) are smaller than the standard deviation of a single model between runs (0.0045–0.0097).
- **The choice of fitness changes what the search finds.** AUC saturates. Log-loss leaves more room for the search, but the winner's score is too optimistic for both methods (section 4.5). With cross-validation the GA's standard deviation on test was lower (0.0051 against 0.0087), but that of random search was not (0.0070 in both), and the search needs 3 times more trainings. The size penalty gives the best trade-off.
- **The largest gain comes from ensembles:** an ensemble of 5 architectures has the highest mean in every experiment (the random-search ensemble in exp. 1, the GA ensemble in exp. 2–5). The search produces many good and diverse architectures "for free", and the ensemble uses the best 5.
- **The practical value of neuroevolution here** is finding much smaller networks at the same quality: 59 thousand parameters against 220 thousand for the hand-made network. That means less memory for the weights and a cheap ensemble.

**Limitations:**
- **Noisy fitness.** Only 3 epochs and a single training seed to evaluate fitness; it favours networks that learn quickly or that are lucky with that seed.
- **A single λ tested** for the size penalty, and a single GA configuration (population 20, 15 generations).
- **A single data set**, with a small validation set. The Youden threshold estimated on 135 normal cases is noisy.
- **The runs are not fully independent** with respect to the data: they all use the same training/validation/test split. The variation between runs therefore measures the uncertainty of the search and of training, not the uncertainty due to the choice of data. The five experiments also share the same 30 seeds, so they start from the same initial populations and their random searches sample the same architectures: they are not five independent confirmations.
- **The ranking of the experiments is read on the test set.** Inside a run nothing is chosen on test, but "exp. 4 is the best" compares test AUCs. On validation the five GA ensembles are almost tied (0.9973–0.9979), and on test the lead of exp. 4 over exp. 1 is not significant (0.9652 against 0.9634, paired Wilcoxon p = 0.11). The value 0.9652 is therefore slightly optimistic.
- **Compute times at 64×64.** Two runs (seeds 13 and 14) ran 4–5 times slower because the GPU's clock was throttled. The results are not affected, but the mean times at 64×64 are overestimated; that is why we report medians.

## 6. Conclusions

We implemented a complete genetic algorithm for CNN architecture search and evaluated it rigorously: 5 experiments × 30 runs, comparison at an equal budget, the test set used only for the final models, the Holm correction, effect sizes and an explicit analysis of the number of runs.

1. The GA optimizes significantly better than random search in every experiment.
2. On test, a single GA model reaches AUC ≈ 0.96, the same as the alternatives. Its mean differences from random search and from the hand-made network (at most 0.004 AUC) are smaller than its standard deviation between runs.
3. The ensemble of the best 5 GA architectures, with the size penalty, has the highest mean AUC: 0.9652 ± 0.0035 (balanced accuracy 0.863 at the threshold chosen on validation). On AUC it beats the hand-made network, but does not differ significantly from the random-search ensemble. On balanced accuracy it does not differ significantly from the hand-made network either.
4. The size penalty finds networks ~4.5 times smaller with no loss of performance.
5. 64×64 resolution brings no gain for this problem.
6. The efficient number of runs is 15–26, depending on the experiment, for the 15 of 25 comparisons that 30 runs can detect without the Holm correction.

**Future work:**
- true multi-objective optimization (for example NSGA-II) instead of the linear penalty;
- more epochs to evaluate fitness, or early stopping inside the fitness;
- data augmentation;
- validation on an external data set.

## References

1. S. Belciug, *Modele de calcul neuronal și evolutiv* (Neural and Evolutionary Computing Models), lecture notes (lectures 1–9), Master's programme in Computer Science, Department of Computer Science, University of Craiova, academic year 2026–2027.
2. J. Yang, R. Shi, D. Wei, Z. Liu, L. Zhao, B. Ke, H. Pfister, B. Ni, *MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification*, Scientific Data 10, 41, 2023.
3. D. S. Kermany et al., *Identifying medical diagnoses and treatable diseases by image-based deep learning*, Cell 172(5), 1122–1131.e9, 2018.
4. A. E. Eiben, J. E. Smith, *Introduction to Evolutionary Computing*, 2nd ed., Natural Computing Series, Springer, 2015.
5. K. O. Stanley, R. Miikkulainen, *Evolving neural networks through augmenting topologies*, Evolutionary Computation 10(2), 99–127, 2002.
6. E. Real, A. Aggarwal, Y. Huang, Q. V. Le, *Regularized evolution for image classifier architecture search*, Proceedings of AAAI 33, 4780–4789, 2019.
7. H. B. Mann, D. R. Whitney, *On a test of whether one of two random variables is stochastically larger than the other*, Annals of Mathematical Statistics 18(1), 50–60, 1947.
8. F. Wilcoxon, *Individual comparisons by ranking methods*, Biometrics Bulletin 1(6), 80–83, 1945.
9. S. Holm, *A simple sequentially rejective multiple test procedure*, Scandinavian Journal of Statistics 6(2), 65–70, 1979.
10. W. J. Youden, *Index for rating diagnostic tests*, Cancer 3(1), 32–35, 1950.
11. D. S. Kerby, *The simple difference formula: an approach to teaching nonparametric correlation*, Comprehensive Psychology 3, article 11.IT.3.1, 2014.
12. G. E. Noether, *Sample size determination for some common nonparametric tests*, Journal of the American Statistical Association 82(398), 645–647, 1987.
13. R. R. Selvaraju et al., *Grad-CAM: Visual explanations from deep networks via gradient-based localization*, Proceedings of the IEEE International Conference on Computer Vision (ICCV), 618–626, 2017.
14. G. C. Cawley, N. L. C. Talbot, *On over-fitting in model selection and subsequent selection bias in performance evaluation*, Journal of Machine Learning Research 11(70), 2079–2107, 2010.
15. J. Bergstra, Y. Bengio, *Random search for hyper-parameter optimization*, Journal of Machine Learning Research 13(10), 281–305, 2012.
16. B. Lakshminarayanan, A. Pritzel, C. Blundell, *Simple and scalable predictive uncertainty estimation using deep ensembles*, Advances in Neural Information Processing Systems 30, 2017.

## Appendix A. Reproducing the results

Run every command from the project folder. They are also available as VS Code configurations (Run and Debug).

1. The full campaign (5 experiments × 30 runs, ~2 days on an RTX 2060): `powershell -ExecutionPolicy Bypass -File experiments\run_campaign.ps1`. Finished runs are skipped, so the campaign can be stopped and resumed.
2. A single experiment, for example exp. 4: `.venv\Scripts\python.exe experiments\run_all.py --seeds 0 1 2 … 29 --fitness logloss --size-penalty 0.01 --tag size`.
3. The figures of one experiment: `.venv\Scripts\python.exe experiments\make_figures.py --tag size`.
4. The comparison between experiments (Tables 1–5, Figure 1): `.venv\Scripts\python.exe experiments\compare_experiments.py`, which writes `analysis\comparison.md`. That file gives the mean minutes per run; the medians and the final diversity of Table 3 come from `results*\seed_N.json`. The Friedman test and the exp. 4 vs exp. 2 tests of section 4.6 use scipy (`friedmanchisquare`, `wilcoxon`) on the same files.
5. The number-of-runs analysis (section 4.11): `.venv\Scripts\python.exe experiments\runs_analysis.py`, which writes `analysis\runs_analysis.json` and `figures_runs\`. The power with the Holm correction is computed in Part 14 of the notebook: the same bootstrap (2000 samples of 30 runs) with all 6 tests of Table 2, and `holm` from `src\stats.py` applied to each sample.
6. The checks of section 4.5 and the random orders of section 4.11 (~20 minutes): `.venv\Scripts\python.exe experiments\extra_checks.py`, which writes `analysis\extra_checks.json`. The winners in `results_logloss\seed_N.json` are scored again as in the search: first with the seeds N + 1000·k (k = 1–4), then with seed N and 4 new splits, in which 524 training images (same class ratio) change places with the official validation set.
7. Grad-CAM: `.venv\Scripts\python.exe experiments\gradcam.py --tag size` (and `--tag size64`).
8. Unit tests: `.venv\Scripts\python.exe -m pytest tests -q`.

The architectures found in every run, with all metrics and confidence intervals, are in `results*/seed_N.json`. The test probabilities are in `results*/test_proba_seed_N.npz`.
