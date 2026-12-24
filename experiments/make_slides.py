"""Build the presentation (English) from the results and figures.

    python experiments/make_slides.py
Writes PRESENTATION.pptx in the project folder. The tables, the p and r of slide 6, the AUC values with 4 decimals and the balanced
accuracies come from analysis/comparison.json, so run compare_experiments.py first. The other numbers in the text (network sizes, run
times, numbers of runs, ranges of p and r, the SD 0.0045) are typed in from REPORT.md: change them by hand if the results change.
"""
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
_cmp = json.loads((ROOT / "analysis" / "comparison.json").read_text(encoding="utf-8"))
CMP, RES = _cmp["experiments"], _cmp["resolution"]

NAVY = RGBColor(0x0B, 0x2F, 0x4E)
TEAL = RGBColor(0x1B, 0x7F, 0x8C)
CORAL = RGBColor(0xE0, 0x5A, 0x3B)
INK = RGBColor(0x1E, 0x29, 0x33)
MUTED = RGBColor(0x5F, 0x6B, 0x76)
PALE = RGBColor(0xEE, 0xF4, 0xF6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD, BODY = "Cambria", "Calibri"
W, H = 13.333, 7.5

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]


def box(slide, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False


def text(slide, x, y, w, h, runs, size=16, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=4):
    """runs: a string, or a list of paragraphs; a paragraph is a string or a list of (text, opts)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = [runs] if isinstance(runs, str) else runs
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(spacing)
        parts = [(para, {})] if isinstance(para, str) else para
        for t, o in parts:
            r = p.add_run(); r.text = t
            f = r.font
            f.name = font; f.size = Pt(o.get("size", size)); f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False); f.color.rgb = o.get("color", color)


def bullets(slide, x, y, w, h, items, size=16):
    text(slide, x, y, w, h, [[("•  ", {"color": TEAL, "bold": True})] + (
        [(it, {})] if isinstance(it, str) else it) for it in items], size=size, spacing=8)


def title(slide, t, sub):
    text(slide, 0.6, 0.35, W - 1.2, 0.8, t, size=32, color=NAVY, font=HEAD, bold=True)
    text(slide, 0.6, 1.1, W - 1.2, 0.45, sub, size=16, color=MUTED)


def footer(slide, n):
    text(slide, 0.6, H - 0.45, 8, 0.3, "Topic 48 · Genetic algorithm for network architecture", size=10, color=MUTED)
    text(slide, W - 1.6, H - 0.45, 1.0, 0.3, str(n), size=10, color=MUTED, align=PP_ALIGN.RIGHT)


def picture(slide, path, x, y, w):
    slide.shapes.add_picture(str(ROOT / path), Inches(x), Inches(y), width=Inches(w))


def stat(slide, x, y, w, value, label, color=CORAL):
    box(slide, x, y, w, 1.55, fill=PALE)
    text(slide, x + 0.25, y + 0.15, w - 0.5, 0.75, value, size=34, color=color, font=HEAD, bold=True)
    text(slide, x + 0.25, y + 0.9, w - 0.5, 0.6, label, size=13, color=INK)


def table(slide, x, y, w, rows, col_w, size, bold_cells=()):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.4 * len(rows)))
    t = shape.table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.text = ""
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.04)
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(val)
            r.font.size = Pt(size); r.font.name = BODY
            r.font.bold = i == 0 or (i, j) in bold_cells
            r.font.color.rgb = WHITE if i == 0 else (CORAL if (i, j) in bold_cells else INK)
            c.fill.solid()
            c.fill.fore_color.rgb = NAVY if i == 0 else (PALE if i % 2 else WHITE)


def new(n=None, dark=False):
    s = prs.slides.add_slide(BLANK)
    if dark:
        box(s, 0, 0, W, H, fill=NAVY)
    if n:
        footer(s, n)
    return s


def m(folder, method):
    return CMP[folder]["methods"][method]["auc_mean"]


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


EXP = [("results", "1. AUC"), ("results_logloss", "2. −log-loss"), ("results_cv", "3. −log-loss, CV"),
       ("results_size", "4. −log-loss + size"), ("results_size64", "5. as 4, at 64×64")]

# 1. Title
s = new(dark=True)
text(s, 0.9, 1.7, 11.5, 1.6, "Genetic algorithm for network architecture", size=44, color=WHITE, font=HEAD, bold=True)
text(s, 0.9, 3.6, 11.5, 0.9, "Automatic search for a convolutional network that detects pneumonia (PneumoniaMNIST)",
     size=22, color=RGBColor(0xBF, 0xDC, 0xE2))
text(s, 0.9, 5.2, 11.5, 1.0, ["Neural and Evolutionary Computing Models · Prof. Smaranda Belciug",
                              "Master MMIA · University of Craiova · Topic 48"], size=16, color=WHITE)
notes(s, "A genetic algorithm that chooses the architecture of a convolutional network by itself "
         "to classify chest X-rays as normal / pneumonia, evaluated on 5 experiments × 30 runs.")

# 2. Problem and goals
s = new(2)
title(s, "Problem and goals", "A network's architecture is usually chosen by trial and error. Can we leave it to evolution?")
cards = [("Data", "PneumoniaMNIST: 5,856 paediatric chest X-rays, 2 imbalanced classes (74% pneumonia in training)."),
         ("Genetic algorithm", "A 16-gene chromosome: convolutional blocks, filters, filter size, pooling, dropout, dense layer, learning rate."),
         ("Sound evaluation", "Equal budget with a random search, a hand-made network, the test set used only at the end, 30 runs, statistical tests.")]
for i, (h, b) in enumerate(cards):
    x = 0.6 + i * 4.1
    box(s, x, 1.9, 3.8, 3.9, fill=PALE)
    box(s, x + 0.3, 2.2, 0.7, 0.7, fill=TEAL, shape=MSO_SHAPE.OVAL)
    text(s, x + 0.3, 2.2, 0.7, 0.7, str(i + 1), size=22, color=WHITE, font=HEAD, bold=True,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.3, 3.1, 3.2, 0.5, h, size=20, color=NAVY, font=HEAD, bold=True)
    text(s, x + 0.3, 3.65, 3.2, 2.0, b, size=15)
text(s, 0.6, 6.15, 12, 0.5, [[("The question: ", {"bold": True, "color": CORAL}),
                              ("does the GA find better architectures than a random search at the same cost, "
                               "and does it show on test?", {})]], size=16)

# 3. Chromosome
s = new(3)
title(s, "Encoding: the 16-gene chromosome", "Integer genes; the genes of inactive blocks are latent (inherited, not expressed)")
genes = [("blocks", "1–4", NAVY)] + [(f"block {b}", "filters · kernel · pool", TEAL) for b in range(1, 5)] + \
        [("dropout", "0–0.5", CORAL), ("dense", "32/64/128", CORAL), ("lr", "1e-4…3e-3", CORAL)]
x = 0.6
for name, val, col in genes:
    w = 2.0 if name.startswith("block ") else 1.0
    box(s, x, 1.9, w - 0.08, 1.2, fill=col)
    text(s, x, 2.0, w - 0.08, 0.5, name, size=15, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    text(s, x, 2.5, w - 0.08, 0.5, val, size=12, color=WHITE, align=PP_ALIGN.CENTER)
    x += w
bullets(s, 0.6, 3.6, 6.3, 3.2, [
    [("Phenotype: ", {"bold": True}), ("Conv → BatchNorm → ReLU → (MaxPool), then Dense → Dropout → output", {})],
    [("Filters ", {"bold": True}), ("8/16/32/64, ", {}), ("kernel ", {"bold": True}), ("3/5/7, ", {}), ("pooling ", {"bold": True}), ("yes/no", {})],
    [("Repair: ", {"bold": True}), ("at most 3 poolings, so every chromosome is valid", {})],
    [("Search space: ", {"bold": True}), ("≈ 9.6·10⁷ chromosomes", {})]], size=16)
box(s, 7.3, 3.6, 5.4, 2.4, fill=PALE)
text(s, 7.6, 3.8, 4.9, 2.6, [[("Example found by the GA (exp. 4)", {"bold": True, "color": NAVY, "size": 16})],
                             "conv3×3(8)+pool → conv5×5(32)+pool →",
                             "conv3×3(8) → conv3×3(32)+pool →",
                             "dense(32), dropout 0.1, lr 3e-3",
                             [("21 thousand parameters, ~11 times fewer than the hand-made network", {"italic": True, "color": MUTED, "size": 14})]],
     size=15, spacing=6)

# 4. GA
s = new(4)
title(s, "The genetic algorithm", "The course's operators, on a small budget: population 20, at most 15 generations")
steps = ["Random initial population", "Fitness: 3 epochs, validation score", "Tournament selection (k = 3)",
         "Uniform crossover (p = 0.8)", "Creep / reset mutation (1/16)", "Elitism: 2 individuals"]
for i, st_ in enumerate(steps):
    x = 0.6 + (i % 3) * 4.1
    y = 1.9 + (i // 3) * 1.55
    box(s, x, y, 3.8, 1.25, fill=PALE if i % 2 else RGBColor(0xDD, 0xEC, 0xEF))
    text(s, x + 0.25, y + 0.1, 0.6, 1.05, str(i + 1), size=30, color=TEAL, font=HEAD, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.85, y + 0.1, 2.8, 1.05, st_, size=16, anchor=MSO_ANCHOR.MIDDLE)
bullets(s, 0.6, 5.2, 12, 1.6, [
    [("Stopping: ", {"bold": True}), ("15 generations or 5 generations without improvement (on average after 11–13 generations)", {})],
    [("Cache by phenotype: ", {"bold": True}), ("each architecture is trained once; budget = distinct trainings (~170 per search)", {})],
    [("Fitness: ", {"bold": True}), ("AUC · −log-loss · −log-loss with 3-fold CV · −log-loss − 0.01·log₁₀(parameters)", {})]], size=15)

# 5. Protocol
s = new(5)
title(s, "Experimental protocol", "5 experiments × 30 runs = 150 runs (300 searches), ~73,000 trained networks")
flow = ["GA searches\n(N trainings)", "Random search\n(same N)", "Full retraining\n(30 epochs, early stopping)",
        "Threshold on validation\n(Youden index)", "Test\nonly at the end"]
for i, f in enumerate(flow):
    x = 0.6 + i * 2.5
    box(s, x, 1.85, 2.2, 1.3, fill=NAVY if i in (0, 4) else TEAL)
    text(s, x + 0.1, 1.85, 2.0, 1.3, f.split("\n"), size=14, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, spacing=0)
    if i < 4:
        box(s, x + 2.22, 2.35, 0.26, 0.3, fill=CORAL, shape=MSO_SHAPE.RIGHT_ARROW)
text(s, 0.6, 3.45, 12, 0.4, [[("5 final models: ", {"bold": True, "color": NAVY}),
                             ("GA · random search · hand-made network · GA ensemble (top 5) · random ensemble (top 5)", {})]], size=15)
rows = [["Experiment", "Resolution", "Fitness"]] + [[lbl.split(". ")[0], "64×64" if "64" in lbl else "28×28",
                                                    {"results": "validation AUC", "results_logloss": "−log-loss on validation",
                                                     "results_cv": "−log-loss, 3-fold CV on training only",
                                                     "results_size": "−log-loss − 0.01·log₁₀(parameters)",
                                                     "results_size64": "−log-loss − 0.01·log₁₀(parameters)"}[f]] for f, lbl in EXP]
table(s, 0.6, 4.0, 8.0, rows, [1.6, 1.5, 4.9], size=13)
box(s, 9.0, 4.0, 3.7, 2.45, fill=PALE)
text(s, 9.25, 4.15, 3.3, 2.2, [[("Statistics", {"bold": True, "color": NAVY, "size": 17})],
                               "Mann–Whitney (GA vs random)", "Wilcoxon (paired by seed)",
                               "Holm correction, 6 tests/experiment", "effect size r", "bootstrap CI for AUC"], size=14, spacing=3)

# 6. Search: GA beats random
s = new(6)
title(s, "In the search, the GA beats random search", "Same number of trained networks; significant in all 5 experiments")
picture(s, "figures_size/ga_vs_random.png", 0.5, 1.7, w=7.4)
text(s, 0.6, 5.98, 7.4, 0.3, "Chart: exp. 4, mean ± 1 standard deviation, 30 runs", size=12, color=MUTED)
ps = [CMP[f]["tests"]["ga_vs_random_search_fitness_mannwhitney"] for f, _ in EXP]
stat(s, 8.4, 1.8, 4.3, f"p Holm ≤ {max(p['p_holm'] for p in ps):.3f}",
     "Mann–Whitney on search fitness, in every experiment")
stat(s, 8.4, 3.55, 4.3, f"r = {min(p['effect_r'] for p in ps):.2f}–{max(p['effect_r'] for p in ps):.2f}",
     "effect size (rank-biserial correlation)", color=TEAL)
text(s, 8.4, 5.35, 4.3, 1.4, "With AUC as fitness the effect is smallest: validation AUC is already ~0.996 in generation 0 (ceiling effect).",
     size=14, color=MUTED)

# 7. Test: overview
s = new(7)
title(s, "On test, the differences between architectures are small", "Test AUC, mean and 95% CI, 30 runs per experiment")
picture(s, "figures_runs/experiments_overview.png", 0.5, 1.65, w=8.6)
bullets(s, 9.4, 1.9, 3.4, 4.8, [
    "A single GA model does not significantly beat random search on test (difference ≤ 0.004)",
    "The winner's score is too optimistic (selection overfitting), but almost equally for both methods",
    [("The GA ensemble ", {"bold": True}), ("has the highest mean in 4 of 5 experiments, but does not differ significantly from the random ensemble (Holm p ≥ 0.21)", {})]], size=15)

# 8. Statistical tests table
s = new(8)
title(s, "Statistical tests", "Holm-adjusted p (effect size r); highlighted = significant after correction")
cols = [("ga_vs_random_search_fitness_mannwhitney", "GA vs random\n(search)"),
        ("ga_vs_random_test_auc_mannwhitney", "GA vs random\n(test)"),
        ("ga_vs_handmade_test_auc_wilcoxon", "GA vs hand-made\n(test)"),
        ("ga_ens_vs_ga_test_auc_wilcoxon", "GA ensemble\nvs GA"),
        ("ga_ens_vs_handmade_test_auc_wilcoxon", "GA ensemble\nvs hand-made")]
rows = [["Experiment"] + [c[1].replace("\n", " ") for c in cols]]
bold = []
for i, (f, lbl) in enumerate(EXP, start=1):
    row = [lbl]
    for j, (k, _) in enumerate(cols, start=1):
        t = CMP[f]["tests"][k]
        ph = t["p_holm"]
        row.append(f"{'<0.001' if ph < 0.001 else f'{ph:.3f}'} ({t['effect_r']:+.2f})".replace("-", "−"))
        if ph < 0.05:
            bold.append((i, j))
    rows.append(row)
table(s, 0.6, 1.8, 12.1, rows, [2.6, 1.9, 1.9, 1.9, 1.9, 1.9], size=14, bold_cells=bold)
text(s, 0.6, 5.0, 12.1, 1.5, [[("Reading: ", {"bold": True, "color": NAVY}),
                              ("the GA optimizes better (column 1). On test AUC, a single GA model beats the hand-made network only with the size penalty; "
                               "the GA ensemble beats it everywhere, with a very large effect (r = 0.85–0.98).", {})]], size=16)

# 9. Size penalty
s = new(9)
title(s, "The size penalty: networks ~4.5 times smaller", "Exp. 4: fitness = −log-loss − 0.01·log₁₀(parameters)")
picture(s, "figures_size/params_vs_auc.png", 0.5, 1.65, w=7.2)
stat(s, 8.2, 1.75, 4.5, "59 k", "parameters (median), against 266 k without the penalty")
stat(s, 8.2, 3.45, 4.5, "27 / 30", "runs in which the GA network is smaller than the hand-made network (220 k)", color=TEAL)
text(s, 8.2, 5.2, 4.5, 1.5, [[("No loss: ", {"bold": True}),
                             (f"test AUC {m('results_size', 'ga'):.4f}, the smallest standard deviation of a single GA model (0.0045) and the only experiment in which "
                              "a single GA model beats the hand-made network (Holm p = 0.002).", {})]], size=14)

# 10. Ensembles + threshold
s = new(10)
title(s, "Ensembles and the decision threshold", "Ensemble = mean probability of the best 5 distinct architectures")
picture(s, "figures_size/test_auc_boxplot.png", 0.5, 1.65, w=7.4)
text(s, 0.6, 4.82, 7.4, 0.3, "Chart: exp. 4, 30 runs", size=12, color=MUTED)
e = CMP["results_size"]["methods"]["ga_ens"]
stat(s, 8.3, 1.75, 4.4, f"{e['auc_mean']:.4f}", "test AUC, GA ensemble of exp. 4 (the highest mean)")
stat(s, 8.3, 3.45, 4.4, f"{e['bal_acc_05']:.3f} → {e['bal_acc_youden']:.3f}",
     "balanced accuracy: threshold 0.5 → Youden threshold chosen on validation", color=TEAL)
text(s, 8.3, 5.2, 4.4, 1.5, "At 0.5, sensitivity is ~0.99 but specificity only ~0.66: the normal X-rays of the test set score higher "
                            "than those of validation. The Youden threshold raises specificity to ~0.74, and sensitivity drops only to ~0.98.", size=14)

# 11. 64x64
s = new(11)
title(s, "64×64 resolution does not help", "Same settings as exp. 4; difference 64×64 − 28×28, pairs by seed (Wilcoxon)")
names = {"ga": "GA", "random": "Random search", "handmade": "Hand-made network", "ga_ens": "GA ensemble", "random_ens": "Random ensemble"}
rows = [["Method", "AUC 28×28", "AUC 64×64", "Difference", "p"]]
res = {k: RES[f"64_vs_28_{k}_wilcoxon"] for k in names}
for k, lbl in names.items():
    r = res[k]
    rows.append([lbl, f"{m('results_size', k):.4f}", f"{m('results_size64', k):.4f}", f"{r['mean_diff']:+.4f}".replace("-", "−"),
                 f"{r['p']:.4f}" if r["p"] < 0.01 else f"{r['p']:.3f}"])
table(s, 0.6, 1.85, 7.6, rows, [2.4, 1.3, 1.3, 1.3, 1.3], size=14)
bullets(s, 8.7, 1.9, 4.1, 4.6, [
    "Every method is slightly weaker; for the ensembles the difference is significant (after Holm)",
    "3 epochs in the fitness may be too few for the larger networks",
    "Same number of training images, larger models",
    [("Cost: ", {"bold": True}), ("~7 times more time per run (42 against ~6 minutes)", {})]], size=15)

# 12. Number of runs
s = new(12)
title(s, "How many runs are needed?", "Power estimated by bootstrap (2000 resamples for each n) and analytical formulas")
picture(s, "figures_runs/power_vs_runs.png", 0.4, 1.6, w=12.5)
text(s, 0.6, 4.25, 12.1, 2.6, [
    [("Efficient number of runs: ", {"bold": True, "color": NAVY}),
     ("25 / 23 / 15 / 19 / 26 for exp. 1–5, for the 15 of 25 comparisons that 30 runs can detect without the Holm correction.", {})],
    [("GA ensemble vs hand-made: ", {"bold": True}), ("7–10 runs.  ", {}),
     ("GA vs random in the search: ", {"bold": True}), ("14–25 runs.", {})],
    [("GA vs random on test ", {"bold": True}),
     ("(at most 0.004 AUC) would need 62–3271 runs.", {})]],
    size=15, spacing=10)

# 13. Grad-CAM
s = new(13)
title(s, "Grad-CAM: where the network looks", "GA model of the run with the median AUC; true/false positives and negatives")
picture(s, "figures_size/gradcam.png", 0.5, 1.6, w=9.2)
picture(s, "figures_size64/gradcam.png", 0.5, 4.2, w=9.2)
text(s, 10.0, 1.7, 2.8, 5.0, [[("28×28: ", {"bold": True, "color": NAVY}),
                              ("the activation is concentrated on the mediastinum, heart and diaphragm; in some images it also appears in the upper corners.", {})],
                             [("64×64: ", {"bold": True, "color": NAVY}),
                              ("the maps are more diffuse, and in all 8 images the strongest point is in a corner or next to it.", {})],
                             [("Top: 28×28 (exp. 4, seed 5). Bottom: 64×64 (exp. 5, seed 24).", {"color": MUTED})],
                             [("Grad-CAM shows where the network looks; it does not prove that it recognizes lesions.", {"italic": True})]],
     size=15, spacing=12)

# 14. Conclusions
s = new(dark=True)
text(s, 0.9, 0.6, 11.5, 0.9, "Conclusions", size=36, color=WHITE, font=HEAD, bold=True)
concl = ["The GA is a better optimizer than random search at an equal budget (all 5 experiments)",
         "On test, the architecture matters little: every method reaches AUC ≈ 0.96",
         f"Highest mean AUC: the ensemble of the best 5 GA architectures, {e['auc_mean']:.4f} (balanced accuracy {e['bal_acc_youden']:.3f})",
         "The size penalty gives networks ~4.5 times smaller, with no loss of performance",
         "64×64 brings no gain; the validation threshold adds on average 1–4 points of balanced accuracy (28×28)"]
for i, c in enumerate(concl):
    y = 1.75 + i * 0.95
    box(s, 0.9, y, 0.55, 0.55, fill=CORAL, shape=MSO_SHAPE.OVAL)
    text(s, 0.9, y, 0.55, 0.55, str(i + 1), size=18, color=WHITE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 1.75, y, 10.8, 0.55, c, size=18, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.9, 6.6, 11.5, 0.5, "Thank you! Questions?", size=20, color=RGBColor(0xBF, 0xDC, 0xE2), font=HEAD, bold=True)

prs.core_properties.title = "Genetic algorithm for network architecture"
prs.core_properties.author = prs.core_properties.last_modified_by = ""
prs.save(ROOT / "PRESENTATION.pptx")
print("written", ROOT / "PRESENTATION.pptx")
