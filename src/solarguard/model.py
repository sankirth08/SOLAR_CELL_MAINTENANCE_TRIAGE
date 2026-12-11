import torch
from torch import nn
from torchvision import models


def build_model(pretrained=True):
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 1)
    return model


def predict_tta(model, batch):
    """Return mean probability and augmentation standard deviation for three views."""
    model.eval()
    variants = [batch, torch.flip(batch, dims=[3]), torch.flip(batch, dims=[2])]
    preds = []
    with torch.no_grad():
        for x in variants:
            preds.append(torch.sigmoid(model(x).reshape(-1)))
    stack = torch.stack(preds, dim=0)
    return stack.mean(dim=0), stack.std(dim=0, unbiased=False)
