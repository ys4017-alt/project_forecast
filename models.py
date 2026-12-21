"""Sequence models for next-day volatility.

Every model maps a window of daily features, shape (batch, days, features),
to one number per window, shape (batch,): the forecast made on the last day.
"""
import torch
from torch import nn


class LSTM(nn.Module):
    """Adapted from RecurrentModel in the course notebook (Lecture 7)."""

    def __init__(self, d_in, hidden=32):
        super().__init__()
        self.rec = nn.LSTM(d_in, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)
        with torch.no_grad():  # forget-gate bias trick: start with the forget gate mostly open
            self.rec.bias_ih_l0[hidden : 2 * hidden].fill_(1.0)

    def forward(self, x):
        h, _ = self.rec(x)  # (B, T, hidden)
        return self.head(h[:, -1]).squeeze(-1)


MODELS = {"lstm": LSTM}
