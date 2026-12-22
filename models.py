"""Sequence models for next-day volatility.

Every model maps a window of daily features, shape (batch, days, features),
to one number per window, shape (batch,): the forecast made on the last day.
"""
import torch
from torch import nn
from torch.nn import functional as F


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


class CausalConv1d(nn.Module):
    """1-D convolution whose output at time t only sees inputs at times <= t. From the course notebook (Lecture 7)."""

    def __init__(self, c_in, c_out, kernel_size, dilation=1):
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, kernel_size, dilation=dilation)

    def forward(self, x):  # (B, C, T)
        return self.conv(F.pad(x, (self.left_pad, 0)))


class TCNBlock(nn.Module):
    """Causal dilated conv -> ReLU -> dropout, plus a residual connection. From the course notebook (Lecture 7)."""

    def __init__(self, channels, kernel_size, dilation, dropout=0.0):
        super().__init__()
        self.conv = CausalConv1d(channels, channels, kernel_size, dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # (B, C, T)
        return x + self.drop(F.relu(self.conv(x)))


class TCN(nn.Module):
    """Adapted from TCN in the course notebook (Lecture 7).

    With kernel size 2 and 5 levels the receptive field is 32 days, so the default 22-day window is fully seen.
    """

    def __init__(self, d_in, channels=32, kernel_size=2, levels=5, dropout=0.2):
        super().__init__()
        self.inp = nn.Linear(d_in, channels)
        self.blocks = nn.Sequential(*[TCNBlock(channels, kernel_size, 2**i, dropout) for i in range(levels)])
        self.head = nn.Linear(channels, 1)
        self.receptive_field = 1 + (kernel_size - 1) * (2**levels - 1)

    def hidden(self, x):  # (B, T, d_in) -> (B, T, channels)
        return self.blocks(self.inp(x).transpose(1, 2)).transpose(1, 2)

    def forward(self, x):
        return self.head(self.hidden(x)[:, -1]).squeeze(-1)


class Transformer(nn.Module):
    """A small Transformer encoder with a causal mask: day t attends only to days <= t."""

    def __init__(self, d_in, d_model=32, heads=4, layers=2, dropout=0.1, max_days=512):
        super().__init__()
        self.inp = nn.Linear(d_in, d_model)
        # Attention has no sense of order by itself, so each position in the window gets a learned vector.
        self.pos = nn.Parameter(torch.zeros(max_days, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=2 * d_model, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, 1)

    def hidden(self, x):  # (B, T, d_in) -> (B, T, d_model)
        days = x.shape[1]
        mask = nn.Transformer.generate_square_subsequent_mask(days, device=x.device)
        return self.encoder(self.inp(x) + self.pos[:days], mask=mask, is_causal=True)

    def forward(self, x):
        return self.head(self.hidden(x)[:, -1]).squeeze(-1)


MODELS = {"lstm": LSTM, "tcn": TCN, "transformer": Transformer}

if __name__ == "__main__":
    # Causality: changing the last day of the input must leave the hidden states of every earlier day unchanged.
    torch.manual_seed(0)
    x = torch.randn(3, 22, 4)
    later = x.clone()
    later[:, -1] += 1.0
    for name, Model in MODELS.items():
        model = Model(d_in=4).eval()
        assert model(x).shape == (3,), name
        if hasattr(model, "hidden"):
            before, after = model.hidden(x), model.hidden(later)
            assert torch.allclose(before[:, :-1], after[:, :-1], atol=1e-6), name
            assert not torch.allclose(before[:, -1], after[:, -1]), name
    print("ok")
