"""ResNet-18 model builder shared by the MVTec defect classifier and the
legacy ChestMNIST demo."""

import torch.nn as nn
from torchvision import models


def build_resnet18(num_classes: int = 1, pretrained: bool = True) -> nn.Module:
    """ResNet-18 with its final layer replaced by a linear head of size
    ``num_classes``. Outputs raw logits — pair with ``BCEWithLogitsLoss``
    (num_classes=1, binary defect/no-defect) or a multi-label variant
    (num_classes=14, ChestMNIST) rather than baking a sigmoid into the model.
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
