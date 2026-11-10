"""Project 1's eight-unit ReLU network adapted to three output logits."""
from torch import nn


class DiabetesNN(nn.Module):
    def __init__(self, input_size=21, hidden_size=8, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(input_size, hidden_size), nn.ReLU(),
                                     nn.Linear(hidden_size, num_classes))

    def forward(self, x):
        return self.network(x)
