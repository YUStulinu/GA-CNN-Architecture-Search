"""Builds a CNN from an architecture dict produced by genome.decode."""
import torch.nn as nn


def build_cnn(arch, img_size=28):
    layers, c, size = [], 1, img_size  # c = 1: grayscale input
    for b in arch["blocks"]:
        k = b["kernel"]
        layers += [nn.Conv2d(c, b["filters"], k, padding=k // 2),
                   nn.BatchNorm2d(b["filters"]), nn.ReLU()]
        if b["pool"]:
            layers.append(nn.MaxPool2d(2))
            size //= 2
        c = b["filters"]
    layers += [nn.Flatten(),
               nn.Linear(c * size * size, arch["dense"]), nn.ReLU(),
               nn.Dropout(arch["dropout"]),
               nn.Linear(arch["dense"], 1)]  # one logit; P(pneumonia) = sigmoid(logit)
    return nn.Sequential(*layers)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
