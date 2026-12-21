"""Grad-CAM (Selvaraju et al., 2017): where does the GA-found network look?

Takes the run whose GA model has the median test AUC in a results folder,
retrains that model (training is deterministic, so it is the same model as in the
experiment), and draws Grad-CAM heat maps on the last convolutional block for
test images: correct pneumonia, correct normal, a false positive, a false negative.

    python experiments/gradcam.py --tag size64
Writes figures_<tag>/gradcam.png.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load_pneumonia  # noqa: E402
from src.genome import describe  # noqa: E402
from src.train import predict_proba, train_model  # noqa: E402


def grad_cam(model, x):
    """Heat maps (N, H, W) in [0, 1] for the pneumonia logit, from the last conv block's ReLU."""
    layers = list(model)
    last = max(i for i, l in enumerate(layers[:layers.index(next(l for l in layers if isinstance(l, nn.Flatten)))])
               if isinstance(l, nn.ReLU))
    model.eval()
    acts = model[:last + 1](x)
    acts.retain_grad()
    logit = model[last + 1:](acts).squeeze(1)
    logit.sum().backward()
    weights = acts.grad.mean(dim=(2, 3), keepdim=True)  # global-average-pooled gradients
    cam = F.relu((weights * acts).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
    cam = cam / cam.flatten(1).max(1).values.clamp_min(1e-8)[:, None, None]
    return cam.detach().cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="size64")
    a = p.parse_args()
    folder = ROOT / f"results_{a.tag}"
    runs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(folder.glob("seed_*.json"))]
    runs = sorted((r for r in runs if "ga_ens" in r["final"]), key=lambda r: r["final"]["ga"]["test"]["auc"])
    run = runs[len(runs) // 2]
    seed, args, ga = run["seed"], run["args"], run["final"]["ga"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_pneumonia(device, args.get("size", 28))
    model, _ = train_model(ga["arch"], data["train"], data["val"], args["final_epochs"], seed,
                           patience=args["patience"])
    x, y = data["test"]
    proba = predict_proba(model, x)
    print(f"seed {seed}: test AUC {ga['test']['auc']:.4f} in the experiment; "
          f"retrained model now gives the same predictions: "
          f"{np.allclose(proba, np.load(folder / f'test_proba_seed_{seed}.npz')['ga'], atol=1e-5)}")
    pred, yt = proba >= ga["threshold"], y.cpu().numpy().astype(bool)
    groups = {"pneumonia, correct": np.flatnonzero(pred & yt), "normal, correct": np.flatnonzero(~pred & ~yt),
              "false positive": np.flatnonzero(pred & ~yt), "false negative": np.flatnonzero(~pred & yt)}
    rng = np.random.default_rng(0)
    picks = [(g, i) for g, idx in groups.items() for i in rng.choice(idx, min(2, len(idx)), replace=False)]
    cams = grad_cam(model, x[[i for _, i in picks]])

    fig, axes = plt.subplots(2, len(picks), figsize=(2.2 * len(picks), 4.8))
    for j, ((g, i), cam) in enumerate(zip(picks, cams)):
        img = x[i, 0].cpu().numpy()
        axes[0, j].imshow(img, cmap="gray")
        axes[0, j].set_title(f"{g}\np={proba[i]:.2f}", fontsize=8)
        axes[1, j].imshow(img, cmap="gray")
        axes[1, j].imshow(cam, cmap="jet", alpha=0.45)
        for ax in axes[:, j]:
            ax.axis("off")
    fig.suptitle(f"Grad-CAM, GA model of seed {seed} ({args.get('size', 28)}x{args.get('size', 28)}): "
                 f"{describe(ga['arch'])}; threshold {ga['threshold']:.2f} (chosen on validation)", fontsize=8)
    fig.tight_layout()
    out = ROOT / f"figures_{a.tag}"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "gradcam.png", dpi=150)
    print(f"written {out / 'gradcam.png'}")


if __name__ == "__main__":
    main()
