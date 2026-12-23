
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Convolution -> BatchNorm -> ReLU -> optional MaxPooling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pooling: bool = True,
    ):
        super().__init__()

        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]

        if pooling:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AcousticCNN(nn.Module):
    """
    Lightweight 2D CNN for acoustic rotor-like sound detection.

    Input:
        (B, 1, 128, 87)

    Output:
        (B, 2) raw class logits

    Class mapping:
        0 = BACKGROUND
        1 = ROTOR_LIKE
    """

    def __init__(self, num_classes: int = 2):
        super().__init__()

        self.features = nn.Sequential(
            # (B, 1, 128, 87) -> (B, 16, 64, 43)
            ConvBlock(1, 16, pooling=True),

            # (B, 16, 64, 43) -> (B, 32, 32, 21)
            ConvBlock(16, 32, pooling=True),

            # (B, 32, 32, 21) -> (B, 64, 16, 10)
            ConvBlock(32, 64, pooling=True),

            # (B, 64, 16, 10) -> (B, 128, 16, 10)
            ConvBlock(64, 128, pooling=False),
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the 128-dimensional feature representation."""
        x = self.features(x)
        x = self.global_pool(x)
        return torch.flatten(x, start_dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw class logits."""
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(
                f"Expected input shape (B, 1, H, W), got {tuple(x.shape)}"
            )

        features = self.forward_features(x)
        return self.classifier[1:](features)


if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = AcousticCNN().to(device)
    model.eval()

    dummy_input = torch.randn(32, 1, 128, 87).to(device)

    with torch.no_grad():
        features = model.forward_features(dummy_input)
        logits = model(dummy_input)

    total_params = sum(
        parameter.numel() for parameter in model.parameters()
    )

    trainable_params = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("=" * 55)
    print("ACOUSTIC CNN MODEL VERIFICATION")
    print("=" * 55)
    print(f"Device: {device}")
    print(f"GPU: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
    print(f"Input shape: {tuple(dummy_input.shape)}")
    print(f"Feature shape: {tuple(features.shape)}")
    print(f"Output shape: {tuple(logits.shape)}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Output contains NaN: {torch.isnan(logits).any().item()}")
    print("=" * 55)
