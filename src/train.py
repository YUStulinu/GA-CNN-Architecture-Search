"""Training, evaluation and the GA fitness function."""
import copy
import math

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, log_loss, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold

from .model import build_cnn, count_params


def set_seed(seed):
    # Same seed -> same result on GPU too (cuDNN otherwise picks non-deterministic kernels).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)


@torch.no_grad()
def predict_proba(model, x, batch=1024):
    model.eval()
    return torch.cat([torch.sigmoid(model(x[i:i + batch])).squeeze(1)
                      for i in range(0, len(x), batch)]).cpu().numpy()


def metrics(y_true, proba, threshold=0.5):
    y_true = np.asarray(y_true)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "auc": float(roc_auc_score(y_true, proba)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
    }


def youden_threshold(y_true, proba):
    """Decision threshold that maximises sensitivity + specificity - 1 (Youden's J), chosen on validation."""
    fpr, tpr, thr = roc_curve(y_true, proba)
    return float(min(thr[int(np.argmax(tpr - fpr))], 1.0))  # roc_curve's first threshold is +inf


def train_model(arch, train, val, epochs, seed, batch=128, patience=None):
    """Train a CNN built from `arch`.

    With `patience`, stop early on validation AUC and restore the best weights
    (course 6); without it, train for exactly `epochs` (short GA evaluation).
    Returns (model, validation AUC): of the best epoch with `patience`, of the last epoch without.
    """
    set_seed(seed)
    x, y = train
    model = build_cnn(arch, img_size=x.shape[-1]).to(x.device)
    opt = torch.optim.Adam(model.parameters(), lr=arch["lr"])
    # Class imbalance (~74% pneumonia): weight the positive class down.
    pos_weight = (y == 0).sum() / (y == 1).sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    best_auc, best_state, bad = -math.inf, None, 0
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(x), generator=gen).to(x.device)
        for i in range(0, len(x), batch):
            idx = order[i:i + batch]
            opt.zero_grad()
            loss_fn(model(x[idx]).squeeze(1), y[idx]).backward()
            opt.step()
        auc = roc_auc_score(val[1].cpu().numpy(), predict_proba(model, val[0]))
        if auc > best_auc:
            best_auc, bad = auc, 0
            if patience is not None:
                best_state = copy.deepcopy(model.state_dict())
        elif patience is not None:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    if patience is None:  # short training: fitness is the AUC after the last epoch
        best_auc = auc
    return model, float(best_auc)


def fitness(arch, train, val, epochs, seed, size_penalty=0.0, metric="auc"):
    """GA fitness after a short training, optionally minus a size penalty.

    metric="auc": validation AUC, which is already close to 1 on PneumoniaMNIST.
    metric="logloss": minus the validation log-loss, which also rewards confident
    correct predictions. Unlike the training loss, it is not class-weighted.
    """
    model, auc = train_model(arch, train, val, epochs, seed)
    loss = float(log_loss(val[1].cpu().numpy(), predict_proba(model, val[0]), labels=[0, 1]))
    return _fitness_result(auc, loss, count_params(model), size_penalty, metric)


def fitness_cv(arch, train, folds, epochs, seed, size_penalty=0.0, metric="logloss"):
    """Same fitness, averaged over stratified k-fold CV on the training set only.

    The official validation set stays untouched, so selection does not overfit
    those 524 images; it is used only in the final retraining (early stopping, threshold).
    """
    x, y = train
    labels = y.cpu().numpy()
    aucs, losses = [], []
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for tr, va in skf.split(np.zeros(len(labels)), labels):
        tr, va = torch.as_tensor(tr, device=x.device), torch.as_tensor(va, device=x.device)
        model, auc = train_model(arch, (x[tr], y[tr]), (x[va], y[va]), epochs, seed)
        aucs.append(auc)
        losses.append(float(log_loss(labels[va.cpu().numpy()], predict_proba(model, x[va]), labels=[0, 1])))
    return _fitness_result(float(np.mean(aucs)), float(np.mean(losses)), count_params(model),
                           size_penalty, metric)


def _fitness_result(auc, loss, n_params, size_penalty, metric):
    score = auc if metric == "auc" else -loss
    return {"fitness": score - size_penalty * math.log10(n_params),
            "val_auc": auc, "val_logloss": loss, "params": n_params}
