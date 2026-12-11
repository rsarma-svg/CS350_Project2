import torch
import torch.nn as nn
from torchvision import models

# The three ResNets we compare, with their ImageNet weights
ARCHITECTURES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
    "resnet101": (models.resnet101, models.ResNet101_Weights.IMAGENET1K_V2),
}


def build_model(name, num_classes, frozen=False, pretrained=True):
    """ResNet with the ImageNet head replaced by a num_classes-way country head.

    frozen=True: only the new head is trained (the frozen-feature baseline).
    frozen=False: the whole network is fine-tuned.
    """
    constructor, weights = ARCHITECTURES[name]
    model = constructor(weights=weights if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    if frozen:
        for param_name, param in model.named_parameters():
            param.requires_grad = param_name.startswith("fc.")
    return model


def load_model(path, device="cpu"):
    """Load a checkpoint saved by train.py.

    Returns (model, countries, info). The model is in eval mode on `device`,
    countries[i] is the country for output index i, and info holds the run
    details (architecture, mode, hardware, timing, training history).
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(checkpoint["architecture"], len(checkpoint["countries"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    info = {k: v for k, v in checkpoint.items() if k != "state_dict"}
    return model, checkpoint["countries"], info