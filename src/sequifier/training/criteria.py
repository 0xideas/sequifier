"""Unreduced criteria shared by supervised and action objectives."""

from torch import nn

from sequifier.training.accurate_cross_entropy import AccurateCrossEntropyLoss


def unreduced_criterion(name, **kwargs):
    criterion = (
        AccurateCrossEntropyLoss
        if name == "AccurateCrossEntropyLoss"
        else vars(nn)[name]
    )
    return criterion(reduction="none", **kwargs)
