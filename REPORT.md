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

We ran **5 experiments × 30 independent runs** (150 complete searches, ~53,000 trained networks in total): four fitness variants at 28×28 pixels and one variant at 64×64 pixels. The results are tested statistically with Mann–Whitney, Wilcoxon, the Holm correction and effect sizes. Separately, we analysed how many runs each case actually needs.

**Main results:**
1. **The GA is a better optimizer than random search.** In all 5 experiments it finds significantly better architectures on the search criterion (Holm-adjusted p between 0.001 and 0.016, effect r = 0.43–0.56).
2. **On the test set, the gain of a single model is small.** The GA does not beat random search significantly on test in any experiment. The differences (at most 0.004 AUC) are smaller than the noise between runs.
3. **The ensemble of the best 5 GA architectures gives the best result:** test AUC **0.9652 ± 0.0035** (exp. 4). It beats the hand-made network in all experiments (p < 0.0001, r = 0.85–0.98) and a single GA model in 4 of 5 experiments.
4. **The size penalty finds networks ~4.5 times smaller with no loss of performance.** The median is 59 thousand parameters, against 266 thousand without the penalty (p < 0.0001), and 27 of 30 networks are smaller than the hand-made network. It is also the only variant in which a single GA model significantly beats the hand-made network (Holm p = 0.002).
5. **64×64 resolution does not help:** every method is slightly weaker than at 28×28, and computing takes ~8 times longer.
6. **The decision threshold chosen on validation (Youden index)** raises balanced accuracy by 1–4 percentage points, with no new model.
7. **The efficient number of runs is 15–26, depending on the experiment.** For 80% power, the comparison of the GA ensemble with the hand-made network needs 7–10 runs and the search comparison needs 14–25. Differences below 0.004 AUC would need hundreds of runs, so they have no practical importance. The 30 runs cover every case (section 4.11).

---

## 1. Introduction

Designing a neural network involves many choices (how many layers, how many filters, which regularization, which learning rate) that are usually made by trial and error. *Neuroevolution* automates these choices: an evolutionary algorithm [1, 4] explores the space of architectures and keeps the variants that perform better [5, 6].

The project has three goals:
1. **Implement a complete GA** for CNN architecture search: encoding, selection, crossover, mutation, elitism and a stopping criterion.
2. **A sound evaluation:**
   - comparison with baselines at an **equal budget**;
   - the test set used **only once**;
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
| 2 | 28×28 | −log-loss on validation |
| 3 | 28×28 | −log-loss, mean over a stratified 3-fold cross-validation computed *on the training set only* |
| 4 | 28×28 | −log-loss on validation − λ·log₁₀(no. of parameters), with λ = 0.01 |
| 5 | 64×64 | same as exp. 4 |

Architectures with the same phenotype are not retrained: the result comes from a cache. The search budget is therefore measured in **distinct trainings**. All evaluations in a run use the same seed, and cuDNN runs in deterministic mode. The same seed thus gives exactly the same result, and the GA and random search are compared under the same conditions.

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
5. **The test set is used only once**, for the 5 final models. Metrics are reported at threshold 0.5 and at the Youden threshold, plus a 95% bootstrap confidence interval for AUC (2000 resamples).

A run that stops can be resumed. The runs from the first days (10 seeds per experiment) were completed with the ensembles and the Youden threshold by retraining only the final models. The script checked that it reproduced the AUC obtained then exactly, and no run reported a difference.

### 3.5 Statistics

Comparisons are made over the 30 runs of each experiment, at α = 0.05:

| Comparison | Test | Reason |
|---|---|---|
| GA vs random search (search fitness and test AUC) | Mann–Whitney U [7] | independent samples; each method has its own search |
| GA vs hand-made network; GA ensemble vs GA; GA ensemble vs hand-made network | paired Wilcoxon [8] | pairs on the same seed: same data, same initialization of the hand-made network |
| GA ensemble vs random ensemble | Mann–Whitney U | independent samples |
| the same method at 64×64 vs 28×28 | paired Wilcoxon | pairs by seed |

The 6 comparisons of one experiment form a family, and their p-values are adjusted with the **Holm method** [9], to control the type I error over several tests on the same data.

Besides p we report the **effect size**, as the rank-biserial correlation r ∈ [−1, 1]:
- for Mann–Whitney, r = 2U/(n₁n₂) − 1, equal to Cliff's delta;
- for Wilcoxon, r = (W⁺ − W⁻)/(W⁺ + W⁻) [11].

r > 0 means that the first method tends to have larger values.

### 3.6 How many runs are needed

For each experiment we analysed the effect of the number of runs n in three ways:

1. **Precision.** The half-width of the 95% t confidence interval for the mean test AUC. The number of runs for a target precision E is the smallest n with t₀.₉₇₅,ₙ₋₁·s/√n ≤ E, for E = 0.005, 0.002 and 0.001.
2. **Stability.** The running mean after the first n runs, and the first n from which the mean stays within ±0.001 of its final value.
3. **Statistical power.** n runs are drawn by bootstrap from the 30, with replacement (2000 repetitions for each n). Power is the share of samples in which the comparison is significant (p < 0.05). For paired comparisons, both methods use the same seeds.

As an independent check, n for 80% power is also estimated analytically:
- Mann–Whitney: Noether's formula [12], N_total = (z₀.₉₇₅ + z₀.₈)² / (3(P − 0.5)²), with P = (r + 1)/2;
- Wilcoxon: the paired t-test formula, divided by the asymptotic relative efficiency 3/π.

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
- `make_figures.py`, `compare_experiments.py`, `runs_analysis.py` and `gradcam.py` produce the analyses and figures.

There are 10 unit tests (pytest). Every configuration can be run from VS Code.

**Compute time, median per run:**
- 28×28: 5.4–5.9 minutes;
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

The hand-made network gives exactly the same values in experiments 1–4. It does not depend on the search, and its training is deterministic for a given seed. The match confirms that the whole training pipeline is reproducible.

![All experiments](figures_runs/experiments_overview.png)

*Figure 1. Test AUC (mean and 95% confidence interval) for every method and experiment.*

*Table 2. Statistical tests. In each cell: p; Holm-adjusted p; effect size r. In **bold**: significant after the Holm correction.*

| Experiment | GA vs random, search fitness (MW) | GA vs random, test (MW) | GA vs hand-made, test (W) | GA ensemble vs GA (W) | GA ensemble vs random ensemble (MW) | GA ensemble vs hand-made (W) |
|---|---|---|---|---|---|---|
| 1. AUC | **0.004; 0.016; +0.43** | 0.340; 0.681; −0.14 | 0.017; 0.052; +0.49 | **0.002; 0.008; +0.64** | 0.865; 0.865; −0.03 | **<0.001; <0.001; +0.96** |
| 2. −log-loss | **<0.001; 0.001; +0.56** | 0.796; 1.000; +0.04 | 0.164; 0.493; +0.29 | **0.002; 0.008; +0.63** | 0.673; 1.000; +0.06 | **<0.001; <0.001; +0.89** |
| 3. −log-loss, CV | **<0.001; 0.001; +0.56** | 0.193; 0.386; +0.20 | 0.031; 0.093; +0.45 | 0.021; 0.083; +0.48 | 0.610; 0.610; +0.08 | **<0.001; <0.001; +0.85** |
| 4. −log-loss + size | **<0.001; 0.002; +0.53** | 0.109; 0.217; +0.24 | **<0.001; 0.002; +0.68** | **<0.001; 0.001; +0.83** | 0.141; 0.217; +0.22 | **<0.001; <0.001; +0.98** |
| 5. 64×64 | **<0.001; 0.003; +0.52** | 0.054; 0.161; +0.29 | 0.177; 0.354; +0.29 | **0.004; 0.016; +0.59** | 0.569; 0.569; +0.09 | **<0.001; <0.001; +0.89** |

*Table 3. Search effort and network size (median over runs).*

| Experiment | Minutes per run | GA generations | Trainings per search | Final diversity | GA parameters | Random parameters | Runs where GA beats random on test |
|---|---|---|---|---|---|---|---|
| 1. AUC | 5.5 | 11.0 | 166 | 0.25 | 244 k | 108 k | 12 / 30 |
| 2. −log-loss | 5.9 | 11.5 | 170 | 0.23 | 266 k | 215 k | 16 / 30 |
| 3. −log-loss, CV | 16.0 | 11.4 | 166 | 0.23 | 441 k | 323 k | 16 / 30 |
| 4. −log-loss + size | 5.4 | 10.8 | 163 | 0.25 | **59 k** | 115 k | 20 / 30 |
| 5. 64×64 | 42.4 | 12.6 | 190 | 0.24 | 159 k | 168 k | 16 / 30 |

Generations, trainings and diversity are means; minutes and parameters are medians. The hand-made network has 220 thousand parameters at 28×28 and 1.07 million at 64×64.

### 4.2 Convergence and diversity

![GA convergence](figures_size/convergence.png)

*Figure 2. Fitness of the best individual and population mean per generation (exp. 4, 30 runs; band = ±1 standard deviation).*

![Diversity](figures_size/diversity.png)

*Figure 3. Population diversity (normalized Hamming distance), exp. 4.*

- The population mean rises quickly in the first 4–6 generations, then levels off.
- The best individual improves more slowly, and the stall criterion stops the search after 11–12 generations on average.
- Diversity falls from ~0.67 to ~0.24: the population converges but does not collapse, so mutation keeps exploring.

### 4.3 GA vs random search at an equal budget

![GA vs random](figures_size/ga_vs_random.png)

*Figure 4. Best fitness found as a function of the number of trained networks (exp. 4, mean over 30 runs).*

**In the search**, the GA reaches a better fitness than random search with the same number of trainings, in all 5 experiments. The differences stay significant after the Holm correction (adjusted p 0.001–0.016) and have a medium-to-large effect (r = 0.43–0.56). The GA is therefore a more efficient optimizer of the criterion it is given.

**On test**, the advantage of a single GA model is no longer significant in any experiment. The mean difference is at most 0.004 AUC, and in exp. 1 it even favours random search (−0.0017). Sections 4.4 and 4.5 explain why.

### 4.4 The ceiling effect (exp. 1)

![Exp. 1 convergence](figures/convergence.png)

*Figure 5. Exp. 1: validation AUC is already ~0.996 in generation 0.*

With AUC as fitness, almost every architecture reaches AUC ≈ 0.99 on validation, and the differences between architectures are of the order of 0.001. The fitness no longer discriminates, so the selection pressure is weak, and exp. 1 has the smallest effect in the search (r = 0.43).

Log-loss (exp. 2–5) also accounts for the confidence of the predictions and separates architectures more clearly (r = 0.52–0.56).

### 4.5 Selection overfitting

Selection is made ~165 times on the same validation set of only 524 images. The more aggressive the search, the more it finds architectures that suit *that* set and do not generalize as well [14]. A validation set used repeatedly effectively becomes part of training. Exp. 2 shows this: a clear gain in the search (r = 0.56), but no gain on test (r = 0.04).

Exp. 3 moves the evaluation to cross-validation on the training set (~1570 images per fold) and leaves the official validation set untouched. The effect:
- the GA's variance falls (0.0051 against 0.0087);
- the GA moves ahead of random search on test again (0.9600 against 0.9581);
- the difference is still not significant, and a run takes ~3 times longer.

### 4.6 The size penalty (exp. 4)

![Size vs performance](figures_size/params_vs_auc.png)

*Figure 6. All architectures evaluated in exp. 4: number of parameters (log scale) against validation AUC, with the GA's Pareto front.*

With the term −0.01·log₁₀(parameters), the GA finds networks **~4.5 times smaller**: a median of **59 thousand** parameters, against 266 thousand in exp. 2 (paired Wilcoxon, p = 2·10⁻⁵, r = −0.95). In 27 of 30 runs the GA network is smaller than the hand-made network (220 thousand).

Test AUC does not drop (0.9607 against 0.9587 in exp. 2, p = 0.34). Exp. 4 is in fact the best experiment:
- the smallest variance for a single GA model (± 0.0045);
- the only one in which a single GA model significantly beats the hand-made network (Holm p = 0.002, r = 0.68);
- the most runs in which the GA beats random search on test (20 of 30);
- the best ensemble (0.9652).

The penalty acts as **architecture-level regularization**: small networks have fewer ways to overfit the validation set. The Pareto front shows that networks with 10–30 thousand parameters already reach AUC ≈ 0.995 on validation.

For a single GA model, the 4 fitness variants at 28×28 do not differ significantly (paired Friedman test, p = 0.59). The advantage of exp. 4 is therefore mainly the network size, not AUC.

### 4.7 Ensembles

Averaging the probabilities of the best 5 distinct architectures is the most reliable way to gain performance [16]:
- **the GA ensemble beats a single GA model** in all experiments (+0.002…+0.005 AUC), significantly after Holm in 4 of 5 (r = 0.59–0.83);
- **it beats the hand-made network** in all experiments, with a very large effect (r = 0.85–0.98, p < 0.0001);
- **it has the smallest variance** of all methods, for example ± 0.0035 in exp. 4 and ± 0.0030 at 64×64.

The GA and random ensembles do not differ significantly (Holm p ≥ 0.21). When 5 models are averaged, the GA's advantage in the search is diluted.

The cost is 5 final trainings instead of one and 5 times more parameters at inference: 389 thousand (median) for the GA ensemble of exp. 4, against 1.2–2.8 million for the ensembles without the size penalty. The size penalty therefore also makes the GA ensemble the cheapest.

### 4.8 The decision threshold (Youden)

*Table 4. Balanced accuracy on test: threshold 0.5 → threshold chosen on validation (Youden).*

| Experiment | GA | Random search | Hand-made network | GA ensemble | Random ensemble |
|---|---|---|---|---|---|
| 1. AUC | 0.830 → 0.845 | 0.835 → 0.851 | 0.833 → 0.853 | 0.840 → 0.858 | 0.836 → 0.857 |
| 2. −log-loss | 0.829 → 0.850 | 0.831 → 0.843 | 0.833 → 0.853 | 0.832 → 0.861 | 0.837 → 0.861 |
| 3. −log-loss, CV | 0.827 → 0.851 | 0.825 → 0.855 | 0.833 → 0.853 | 0.838 → 0.853 | 0.837 → 0.858 |
| 4. −log-loss + size | 0.813 → 0.853 | 0.827 → 0.843 | 0.833 → 0.853 | 0.827 → 0.863 | 0.842 → 0.865 |
| 5. 64×64 | 0.817 → 0.840 | 0.815 → 0.844 | 0.833 → 0.854 | 0.821 → 0.834 | 0.831 → 0.830 |

At threshold 0.5, every model has **very high sensitivity** (~0.98–0.99) and **modest specificity** (~0.64–0.70). They rarely miss pneumonia, but they misclassify some of the normal cases. The cause is the difference in distribution between training/validation (26% normal) and test (37.5% normal).

The threshold chosen on validation (median between 0.5 and 0.8) raises balanced accuracy by **1–4 percentage points** at 28×28. For example, the GA ensemble of exp. 4 reaches:
- balanced accuracy 0.863;
- sensitivity 0.983;
- specificity 0.743;
- F1 0.920.

At 64×64 the gain is smaller, and for the random ensemble it is zero. Validation has only 135 normal cases, so the threshold estimated on it is noisy.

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
| Random ensemble | −0.0032 | 0.004 | −0.60 |

The higher resolution **does not improve** the result. Every method is slightly weaker, and for the ensembles the difference is significant. Likely reasons:
- **3 epochs in the search** are less representative for the larger networks at 64×64;
- **the 3-pooling limit** leaves 8×8 feature maps, and therefore large dense layers (the hand-made network has 1.07 million parameters) that overfit more easily;
- **the training set stays the same** (4708 images), although the models are larger.

Computing took ~8 times longer per run. The practical conclusion: for this problem, 28×28 is enough.

### 4.10 Grad-CAM

![Grad-CAM 28x28](figures_size/gradcam.png)

*Figure 9. Grad-CAM for the GA model of the run with the median AUC (exp. 4, 28×28, seed 5, threshold 0.82).*

![Grad-CAM 64x64](figures_size64/gradcam.png)

*Figure 10. Grad-CAM for the GA model of the run with the median AUC (exp. 5, 64×64, seed 24, threshold 0.48).*

In both cases the retrained model gave exactly the same predictions as in the experiment.

**At 28×28**, the activation is concentrated in the lower central area: the mediastinum, the heart and the diaphragm.
- In pneumonia cases, the hot zone covers the lung bases and the mediastinum.
- In correctly classified normal cases, the activation is weak and moves to the bottom edge of the image, that is, the model finds no evidence of pneumonia.

**At 64×64**, the maps are more diffuse and follow the lung fields and the ribs. But there are also activations at the edges and corners of the image.

The low resolution allows only coarse localization, and the activations at the edges may point to cues unrelated to the disease, for example patient positioning or collimation. Grad-CAM therefore shows where the network looks, but it **does not prove** that it recognizes lung lesions. A model with an AUC of 0.96 can also use such shortcuts.

### 4.11 Number of runs

The analysis uses the 30 runs of each experiment and answers two questions: how many runs are needed for a precise mean, and how many for a comparison to be detected reliably.

**Precision of the mean.** A single GA model has the largest variance, so it needs the most runs:

- for ±0.005 AUC, 6–15 runs are enough;
- for ±0.002 AUC, the GA needs 22–76 runs, but the GA ensemble needs only 11–22 and the hand-made network 15–17;
- for ±0.001 AUC, the GA would need 80–293 runs, which is impractical.

With 30 runs, the half-width of the confidence interval is 0.0017–0.0032 AUC for the GA and 0.0011–0.0017 for the GA ensemble.

**Stability of the mean.** The GA's running mean stays within ±0.001 of its final value from run 16–22 in exp. 1, 2, 3 and 5. In exp. 4 it stays there from run 3. For the GA ensemble the threshold is run 3–14.

![Confidence interval half-width](figures_runs/ci_halfwidth_vs_runs.png)

*Figure 11. Half-width of the 95% confidence interval for the mean test AUC, as a function of the number of runs.*

**Power of the tests.** Table 6 gives the smallest n at which a comparison is significant (p < 0.05, uncorrected) in at least 80% of the bootstrap resamples. The n estimated with the analytical formula is in parentheses.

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

*Figure 12. Power estimated by bootstrap (2000 resamples with replacement for each n), for every comparison and experiment.*

The bootstrap and the formula give close values, so the estimates are consistent.

**The efficient number of runs for each experiment** is the smallest n that reaches 80% power for every comparison that can reach it within 30 runs:

- **Exp. 1 (AUC): 25 runs.** The search comparison is the slowest, because of the ceiling effect.
- **Exp. 2 (−log-loss): 23 runs**, for the GA ensemble vs the GA.
- **Exp. 3 (cross-validation): 15 runs.** The GA ensemble vs the GA would need ~39 runs, that is ~10 hours of computing in total.
- **Exp. 4 (size penalty): 19 runs.** It is the only experiment in which the GA vs the hand-made network also reaches 80%. The cost is ~1.7 hours.
- **Exp. 5 (64×64): 26 runs**, that is ~18 hours of computing.

**Where more runs do not help.** The comparisons marked "> 30" have effects of at most 0.004 AUC, below the noise introduced by the small validation set. For the GA vs random search on test, the formula asks for 62–3271 runs. Such a small difference can become statistically "significant", but it has no practical importance.

**Conclusion.** The 30 runs cover the efficient number in all 5 experiments, with a margin of 4–15 runs. Exp. 4 has the best cost-to-information ratio: 19 runs of ~5 minutes each.

## 5. Discussion

- **The GA works as a search algorithm.** It converges clearly, its diversity falls in a controlled way, and at an equal budget it finds a better fitness than random search in all 5 experiments, with a medium-to-large effect.
- **The gain in the search does not transfer automatically to test.** On a problem where many architectures reach the ceiling (2 classes, small images), the differences between architectures are smaller than the noise introduced by the small validation set (524 images) and by the random weight initialization.
- **The choice of fitness matters more than the GA's parameters.** AUC saturates. Log-loss discriminates, but it overfits validation. Cross-validation stabilizes the result, but costs 3 times more. The size penalty gives the best trade-off.
- **The largest gain comes from ensembles:** the ensemble of the best 5 architectures is the best model in every experiment. The evolutionary search produces many good and diverse architectures "for free", and the ensemble uses them all.
- **The practical value of neuroevolution here** is finding much smaller networks at the same quality: 59 thousand parameters against 220 thousand for the hand-made network. That means faster inference, less memory and a cheap ensemble.

**Limitations:**
- **Noisy fitness.** Only 3 epochs to evaluate fitness; it favours networks that learn quickly.
- **A single λ tested** for the size penalty, and a single GA configuration (population 20, 15 generations).
- **A single data set**, with a small validation set. The Youden threshold estimated on 135 normal cases is noisy.
- **The runs are not fully independent** with respect to the data: they all use the same training/validation/test split. The variation between runs therefore measures the uncertainty of the search and of training, not the uncertainty due to the choice of data.
- **Compute times at 64×64.** Two runs (seeds 13 and 14) ran ~4 times slower because the GPU's clock was throttled. The results are not affected, but the mean times at 64×64 are overestimated; that is why we report medians.

## 6. Conclusions

We implemented a complete genetic algorithm for CNN architecture search and evaluated it rigorously: 5 experiments × 30 runs, comparison at an equal budget, the test set used only once, the Holm correction, effect sizes and an explicit analysis of the number of runs.

1. The GA optimizes significantly better than random search in every experiment.
2. On test, a single GA model reaches AUC ≈ 0.96, the same as the alternatives. The differences between architectures are smaller than the noise.
3. The ensemble of the best 5 GA architectures, with the size penalty, is the best model: AUC 0.9652 ± 0.0035, balanced accuracy 0.863 at the threshold chosen on validation.
4. The size penalty finds networks ~4.5 times smaller with no loss of performance.
5. 64×64 resolution brings no gain for this problem.
6. The efficient number of runs is 15–26, depending on the experiment; the 30 runs cover all of them.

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
4. The comparison between experiments (Tables 1–5, Figure 1): `.venv\Scripts\python.exe experiments\compare_experiments.py`, which writes `analysis\comparison.md`.
5. The number-of-runs analysis (section 4.11): `.venv\Scripts\python.exe experiments\runs_analysis.py`, which writes `analysis\runs_analysis.json` and `figures_runs\`.
6. Grad-CAM: `.venv\Scripts\python.exe experiments\gradcam.py --tag size`.
7. Unit tests: `.venv\Scripts\python.exe -m pytest tests -q`.

The architectures found in every run, with all metrics and confidence intervals, are in `results*/seed_N.json`. The test probabilities are in `results*/test_proba_seed_N.npz`.
