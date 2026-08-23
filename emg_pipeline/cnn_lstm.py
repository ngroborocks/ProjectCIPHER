"""Module 11 — CNN-LSTM for (B, 8, 375) EMG epochs.

The conv stack is a learned filter bank + envelope detector; the BiLSTM
integrates how the 8-channel activation pattern unfolds across the 1.5 s.
`out_dim` and the `Branch` split let this become one arm of the future
EMG+EEG fusion model without changes: `Branch(n_ch=14)` takes an EEG montage
at a different length and returns the same 128-d vector the EMG arm does.

`Branch(pool=...)` chooses how the BiLSTM's time steps collapse to that
vector. 'mean' is the default and the only one the reported results use.
"""
import torch
import torch.nn as nn

POOLS = ("mean", "last", "attn")


class Branch(nn.Module):
    """Conv filter bank -> BiLSTM -> one vector per trial.

    pool:
        'mean'  average over time (default; what every reported number uses)
        'last'  the final hidden state of each direction, i.e. the forward
                LSTM at the last step concatenated with the backward LSTM at
                the last step *it* consumed. That is h_n, not seq[:, -1]:
                seq[:, -1] would pair the forward summary of the whole trial
                with a backward state that has seen exactly one time step.
        'attn'  one learned score per time step, softmax over time, weighted
                sum. Adds out_dim + 1 parameters and nothing else; the other
                two modes add none, so the default parameter count is
                unchanged.
    """

    def __init__(self, n_ch=8, hidden=64, p=0.3, pool="mean"):
        super().__init__()
        if pool not in POOLS:
            raise ValueError(f"pool must be one of {POOLS}, got {pool!r}")
        self.pool = pool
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
        self.attn = nn.Linear(self.out_dim, 1) if pool == "attn" else None

    def forward(self, x):                          # (B, C, T)
        h = self.cnn(x).permute(0, 2, 1)           # (B, T/4, 64)
        seq, (h_n, _) = self.lstm(h)               # (B, T/4, 2H), (2, B, H)
        if self.pool == "mean":
            z = seq.mean(1)
        elif self.pool == "last":
            z = torch.cat([h_n[0], h_n[1]], dim=1)
        else:
            w = torch.softmax(self.attn(seq), dim=1)   # (B, T/4, 1)
            z = (w * seq).sum(1)
        return self.drop(z)                        # (B, 2H)


class CNNLSTM(nn.Module):
    def __init__(self, n_ch=8, n_classes=10, hidden=64, p=0.3, pool="mean"):
        super().__init__()
        self.branch = Branch(n_ch, hidden, p, pool)
        self.head = nn.Sequential(nn.Linear(self.branch.out_dim, 64), nn.ELU(),
                                  nn.Dropout(0.4), nn.Linear(64, n_classes))

    def forward(self, x):
        return self.head(self.branch(x))


if __name__ == "__main__":   # shape / param test
    m = CNNLSTM()
    x = torch.randn(4, 8, 375)
    print("out", m(x).shape, "params", sum(p.numel() for p in m.parameters()))
    for pool in POOLS:
        n = sum(p.numel() for p in CNNLSTM(pool=pool).parameters())
        print(f"  pool={pool:5} params {n}")
    b = Branch(n_ch=14)      # future EEG arm
    print("eeg branch", b(torch.randn(4, 14, 192)).shape, "out_dim", b.out_dim)
