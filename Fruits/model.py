import paddle
from paddle import nn


class SimpleRipenessCNN(nn.Layer):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2D(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2D(32),
            nn.MaxPool2D(kernel_size=2, stride=2),
            nn.Conv2D(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2D(64),
            nn.MaxPool2D(kernel_size=2, stride=2),
            nn.Conv2D(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2D(128),
            nn.MaxPool2D(kernel_size=2, stride=2),
            nn.Conv2D(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2D(256),
            nn.AdaptiveAvgPool2D((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        x = self.features(x)
        return self.classifier(x)
