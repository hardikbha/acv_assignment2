from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def get_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "gelu":
        return nn.GELU()
    if name == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.1, inplace=True)
    raise ValueError(f"Unsupported activation: {name}")


def get_pool(pooling: str) -> nn.Module:
    pooling = pooling.lower()
    if pooling == "max":
        return nn.MaxPool2d(kernel_size=2, stride=2)
    if pooling == "avg":
        return nn.AvgPool2d(kernel_size=2, stride=2)
    raise ValueError(f"Unsupported pooling: {pooling}")


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, activation: str, use_bn: bool, pooling: str):
        super().__init__()
        padding = kernel_size // 2
        layers: list[nn.Module] = [nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding)]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(get_activation(activation))
        layers.append(get_pool(pooling))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SmallCIFARNet(nn.Module):
    """
    3 CONV + 1 FC network for CIFAR10.
    """

    def __init__(
        self,
        channels: tuple[int, int, int] = (32, 64, 128),
        kernel_size: int = 3,
        activation: str = "relu",
        pooling: str = "max",
        use_bn: bool = True,
        dropout: float = 0.3,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        c1, c2, c3 = channels
        self.features = nn.Sequential(
            ConvBlock(3, c1, kernel_size, activation, use_bn, pooling),
            ConvBlock(c1, c2, kernel_size, activation, use_bn, pooling),
            ConvBlock(c2, c3, kernel_size, activation, use_bn, pooling),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(c3 * 4 * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


def build_model(
    model_name: str,
    num_classes: int = 10,
    small_cnn_kwargs: dict | None = None,
) -> nn.Module:
    model_name = model_name.lower()
    if model_name == "smallcnn":
        kwargs = small_cnn_kwargs or {}
        return SmallCIFARNet(num_classes=num_classes, **kwargs)

    if model_name == "alexnet":
        try:
            model = models.alexnet(weights=None)
        except TypeError:
            model = models.alexnet(pretrained=False)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
        return model

    if model_name == "vgg16":
        try:
            model = models.vgg16(weights=None)
        except TypeError:
            model = models.vgg16(pretrained=False)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
        return model

    if model_name == "googlenet":
        # aux_logits=False keeps a single output tensor in training/eval.
        try:
            model = models.googlenet(weights=None, aux_logits=False)
        except TypeError:
            model = models.googlenet(pretrained=False, aux_logits=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if model_name == "resnet152":
        try:
            model = models.resnet152(weights=None)
        except TypeError:
            model = models.resnet152(pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if model_name == "efficientnet_b1":
        if not hasattr(models, "efficientnet_b1"):
            raise ValueError("Your torchvision version does not provide efficientnet_b1.")
        try:
            model = models.efficientnet_b1(weights=None)
        except TypeError:
            model = models.efficientnet_b1(pretrained=False)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model

    raise ValueError(f"Unsupported model_name: {model_name}")
