"""Transfer-learning models: a pretrained backbone (frozen) with a new classification head."""
import torch.nn as nn
from torchvision import models

BACKBONES = {
    "mobilenet_v3": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.DEFAULT),
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),
}


def build_model(name, num_classes, pretrained=True, freeze=True, dropout=0.3):
    ctor, weights = BACKBONES[name]
    m = ctor(weights=weights if pretrained else None)
    if freeze:
        for p in m.parameters():
            p.requires_grad = False
    if name.startswith("resnet"):
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, num_classes))
    else:  # mobilenet / efficientnet: last Linear of the classifier
        in_f = m.classifier[-1].in_features
        m.classifier[-1] = nn.Linear(in_f, num_classes)
        m.classifier.insert(len(m.classifier) - 1, nn.Dropout(dropout))
    return m


def unfreeze_last(model, n_blocks=2):
    """Optional fine-tuning stage: unfreeze the last n feature blocks."""
    blocks = list(model.layer4.children()) if hasattr(model, "layer4") else list(model.features.children())
    for b in blocks[-n_blocks:]:
        for p in b.parameters():
            p.requires_grad = True


def target_layer(model):
    """Last convolutional block, used by Grad-CAM."""
    return model.layer4[-1] if hasattr(model, "layer4") else model.features[-1]
