import torch
import torch.nn as nn


class EEGCNN(nn.Module):
    def __init__(self, in_channels, n_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, 7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, 7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, 5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.classifier = nn.Linear(128, n_classes)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x.squeeze(-1))


class EEGLSTM(nn.Module):
    """
    Temporal EEG classifier.

    Legacy checkpoints: 1-layer unidirectional LSTM, last hidden state.
    v2 checkpoints: optional downsample + stacked bidirectional LSTM + mean pool.
    """

    def __init__(
        self,
        input_size,
        hidden=64,
        n_classes=3,
        num_layers=1,
        bidirectional=False,
        pool="last",
        seq_len=None,
    ):
        super().__init__()
        self.pool = pool if pool in ("last", "mean") else "last"
        self.seq_len = int(seq_len) if seq_len else None
        self.down = nn.AdaptiveAvgPool1d(self.seq_len) if self.seq_len else None
        self.lstm = nn.LSTM(
            input_size,
            hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        directions = 2 if bidirectional else 1
        self.fc = nn.Linear(hidden * directions, n_classes)

    def forward(self, x):
        # x: (batch, channels, time)
        if self.down is not None:
            x = self.down(x)
        x = x.transpose(1, 2)
        out, _ = self.lstm(x)
        hidden = out.mean(dim=1) if self.pool == "mean" else out[:, -1, :]
        return self.fc(hidden)
