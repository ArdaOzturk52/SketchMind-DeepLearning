from torch import nn


def vision():
    layers = []
    for a, b in [(1, 32), (32, 64), (64, 128)]:
        layers.extend(
            [
                nn.Conv2d(a, b, 3, padding=1),
                nn.BatchNorm2d(b),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
        )
    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(512, 128), nn.ReLU()
    )


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(vision(), nn.Dropout(0.25), nn.Linear(128, 20))

    def forward(self, image, x, n):
        return self.net(image), None
