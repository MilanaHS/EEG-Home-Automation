"""
models/lstm_model.py  &  models/bilstm_model.py
Both LSTM and BiLSTM in one file — selected by `bidirectional` flag.

Architecture:
  Input: (batch, n_channels, n_times)
  → Transpose to (batch, n_times, n_channels)   [treat time as sequence]
  → LSTM / BiLSTM layers
  → Take last hidden state
  → Dropout → Linear(n_classes)

BiLSTM advantage: processes sequence BOTH forward and backward,
capturing pre-stimulus (baseline shift) and post-stimulus (ERP peak) patterns.
"""

import torch
import torch.nn as nn
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import MODEL


class LSTMClassifier(nn.Module):
    """
    Unidirectional LSTM for EEG binary classification.

    Args:
        n_channels:    EEG input channels (input_size to LSTM)
        n_classes:     Output classes (2)
        hidden_size:   LSTM hidden units per layer
        num_layers:    Stacked LSTM layers
        dropout:       Dropout between layers
        bidirectional: If True, becomes BiLSTM (use BiLSTMClassifier alias)
    """

    def __init__(
        self,
        n_channels:    int   = MODEL["n_channels"],
        n_classes:     int   = MODEL["n_classes"],
        hidden_size:   int   = MODEL["lstm"]["hidden_size"],
        num_layers:    int   = MODEL["lstm"]["num_layers"],
        dropout:       float = MODEL["dropout"],
        bidirectional: bool  = False,
    ):
        super().__init__()

        self.bidirectional = bidirectional
        self.hidden_size   = hidden_size
        self.num_layers    = num_layers
        directions         = 2 if bidirectional else 1

        # Input projection: map n_channels → hidden_size for richer representation
        self.input_proj = nn.Linear(n_channels, hidden_size)

        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        # Attention mechanism over time steps
        self.attention = nn.Linear(hidden_size * directions, 1)

        self.dropout    = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size * directions)
        self.classifier = nn.Linear(hidden_size * directions, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, n_channels, n_times)
        Returns:
            logits: (batch, n_classes)
        """
        # (batch, n_times, n_channels) — treat time as sequence
        x = x.permute(0, 2, 1)

        # Input projection: (batch, n_times, hidden_size)
        x = self.input_proj(x)

        # LSTM: output (batch, n_times, hidden * directions)
        lstm_out, _ = self.lstm(x)

        # Attention pooling over time dimension
        # Instead of taking only last hidden state, weight all time steps
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)  # (batch, n_times, 1)
        context = (attn_weights * lstm_out).sum(dim=1)                  # (batch, hidden * directions)

        context = self.layer_norm(context)
        context = self.dropout(context)

        return self.classifier(context)


class BiLSTMClassifier(LSTMClassifier):
    """
    Bidirectional LSTM — identical to LSTMClassifier with bidirectional=True.
    BiLSTM captures:
      Forward pass:  pre-stimulus baseline shifts → blink onset detection
      Backward pass: post-stimulus P300 ERP → blink confirmation
    Combined, it encapsulates the FULL temporal context of a blink event.
    """

    def __init__(
        self,
        n_channels:  int   = MODEL["n_channels"],
        n_classes:   int   = MODEL["n_classes"],
        hidden_size: int   = MODEL["bilstm"]["hidden_size"],
        num_layers:  int   = MODEL["bilstm"]["num_layers"],
        dropout:     float = MODEL["dropout"],
    ):
        super().__init__(
            n_channels=n_channels,
            n_classes=n_classes,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=True,   # Key difference
        )


def get_model(model_type: str) -> nn.Module:
    """Factory function to get model by name."""
    models = {
        "lstm":   LSTMClassifier,
        "bilstm": BiLSTMClassifier,
    }
    if model_type not in models:
        raise ValueError(f"Unknown model type '{model_type}'. Choose from: {list(models.keys())}")
    return models[model_type]()


if __name__ == "__main__":
    for name in ["lstm", "bilstm"]:
        model = get_model(name)
        x = torch.randn(8, 64, 160)
        out = model(x)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"{name.upper()} → output: {out.shape} | params: {params:,}")
