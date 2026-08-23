"""Module 11 — CNN-LSTM for (B, 8, 375) EMG epochs.

The conv stack is a learned filter bank + envelope detector; the BiLSTM
integrates how the 8-channel activation pattern unfolds across the 1.5 s.
`out_dim` and the `Branch` split let this become one arm of the future
EMG+EEG fusion model without changes.
"""
import torch
import torch.nn as nn


class Branch(nn.Module):
    def __init__(self, n_ch=8, hidden=64, p=0.3):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(n_ch, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ELU(),
            nn.Conv1d(32, 64, 5, padding=2),   nn.BatchNorm1d(64), nn.ELU(),
            nn.MaxPool1d(2), nn.Dropout(p),
            nn.Conv1d(64, 64, 3, padding=1),   nn.BatchNorm1d(64), nn.ELU(),
            nn.MaxPool1d(2), nn.Dropout(p),
        )
        self.lstm = nn.LSTM(64, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.4)
        self.out_dim = 2 * hidden

    def forward(self, x):                     # (B, C, T)
        h = self.cnn(x).permute(0, 2, 1)      # (B, T/4, 64)
        seq, _ = self.lstm(h)                 # (B, T/4, 2H)
        return self.drop(seq.mean(1))         # (B, 2H)


class CNNLSTM(nn.Module):
    def __init__(self, n_ch=8, n_classes=10, hidden=64, p=0.3):
        super().__init__()
        self.branch = Branch(n_ch, hidden, p)
        self.head = nn.Sequential(nn.Linear(self.branch.out_dim, 64), nn.ELU(),
                                  nn.Dropout(0.4), nn.Linear(64, n_classes))

    def forward(self, x):
        return self.head(self.branch(x))


if __name__ == "__main__":   # shape / param test
    m = CNNLSTM()
    x = torch.randn(4, 8, 375)
    print("out", m(x).shape, "params", sum(p.numel() for p in m.parameters()))
