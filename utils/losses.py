import torch
import torch.nn as nn


bce = nn.BCEWithLogitsLoss()


def dice_loss(pred, target, smooth=1):
    pred = torch.sigmoid(pred)
    pred = pred.view(-1)
    target = target.view(-1)
    intersection = (pred * target).sum()
    return 1 - ((2 * intersection + smooth) / (pred.sum() + target.sum() + smooth))


def loss_fn(pred, target):
    return bce(pred, target) + dice_loss(pred, target)
