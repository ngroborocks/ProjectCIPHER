"""Module 11 tests — shapes, size, and fusion readiness.

The four tests the module's checklist names are (a)-(d) below. They run on
CUDA when it is available (it is, on the 5090) and fall back to CPU so the
file is not un-runnable off the training machine; `test_device` reports which.
The pool tests after them cover the argument this task added.

Nothing here touches the dataset, so no split question arises.
"""
import pytest
import torch

from emg_pipeline import config as C
from emg_pipeline.cnn_lstm import POOLS, Branch, CNNLSTM

EEG_CH = 14           # a future EEG montage, deliberately not C.N_CH
EEG_LEN = 192
MIN_PARAMS, MAX_PARAMS = 80_000, 120_000


@pytest.fixture(scope="module")
def dev():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def test_device(dev):
    """Not an assertion about the model — it records where (a)-(d) ran."""
    print(f"\n  torch {torch.__version__} running these tests on {dev}"
          + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))


def test_a_emg_forward_shape(dev):
    """(a) CNNLSTM()(randn(4, 8, 375)) -> (4, 10)."""
    m = CNNLSTM().to(dev)
    x = torch.randn(4, C.N_CH, C.EPOCH_LEN, device=dev)
    assert x.shape[2] == 375
    out = m(x)
    assert out.shape == (4, len(C.CLASSES)) == (4, 10)
    assert out.device.type == dev.type
    assert torch.isfinite(out).all()


def test_b_parameter_count(dev):
    """(b) 80k <= parameters <= 120k."""
    n = n_params(CNNLSTM().to(dev))
    assert MIN_PARAMS <= n <= MAX_PARAMS, f"CNNLSTM has {n} parameters"


def test_c_branch_takes_a_future_eeg_input(dev):
    """(c) Branch(n_ch=14) on (4, 14, 192), out_dim == 128."""
    b = Branch(n_ch=EEG_CH).to(dev)
    assert b.out_dim == 128
    z = b(torch.randn(4, EEG_CH, EEG_LEN, device=dev))
    assert z.shape == (4, b.out_dim) == (4, 128)
    assert torch.isfinite(z).all()
    # the EMG arm gives the same width from a different channel count and length
    assert Branch(n_ch=C.N_CH).to(dev)(
        torch.randn(4, C.N_CH, C.EPOCH_LEN, device=dev)).shape[1] == b.out_dim


def test_d_batch_of_one_in_eval_mode(dev):
    """(d) a single trial through BatchNorm in eval mode.

    Inference on one trial at a time is the deployment case, and it only works
    because eval() switches BatchNorm to its running statistics: each trial
    must score identically whether it arrives alone or inside a batch. (The
    layer does not actually error on a batch of 1 here — with T = 375 it still
    has 375 values per channel to normalise over — so the thing worth pinning
    is the equality, not an exception.)
    """
    m = CNNLSTM().to(dev).eval()
    batch = torch.randn(4, C.N_CH, C.EPOCH_LEN, device=dev)
    with torch.no_grad():
        one = m(batch[:1])
        assert one.shape == (1, len(C.CLASSES))
        assert torch.isfinite(one).all()
        assert torch.allclose(one, m(batch)[:1], atol=1e-5)


# ---- the pool argument this task added ----------------------------------

@pytest.mark.parametrize("pool", POOLS)
def test_every_pool_gives_the_same_output_shape(dev, pool):
    m = CNNLSTM(pool=pool).to(dev).eval()
    with torch.no_grad():
        out = m(torch.randn(4, C.N_CH, C.EPOCH_LEN, device=dev))
    assert out.shape == (4, len(C.CLASSES))
    assert torch.isfinite(out).all()
    assert MIN_PARAMS <= n_params(m) <= MAX_PARAMS


def test_pool_default_is_mean_and_costs_nothing(dev):
    """Default behaviour and size are exactly what they were before `pool` existed."""
    assert Branch().pool == "mean"
    assert CNNLSTM().branch.pool == "mean"
    base = n_params(CNNLSTM(pool="mean"))
    assert n_params(CNNLSTM(pool="last")) == base
    # attn adds one learned score per time step: out_dim weights + one bias
    assert n_params(CNNLSTM(pool="attn")) == base + Branch().out_dim + 1


def test_attn_weights_are_a_softmax_over_time(dev):
    """attn must be a convex combination of time steps, not an arbitrary map."""
    b = Branch(pool="attn").to(dev).eval()
    x = torch.randn(3, C.N_CH, C.EPOCH_LEN, device=dev)
    with torch.no_grad():
        h = b.cnn(x).permute(0, 2, 1)
        seq, _ = b.lstm(h)
        w = torch.softmax(b.attn(seq), dim=1)
        assert w.shape == (3, seq.shape[1], 1)
        assert torch.allclose(w.sum(1).squeeze(-1), torch.ones(3, device=dev), atol=1e-5)
        assert (w >= 0).all()
        # and the pooled vector is that weighted sum (dropout is off in eval)
        assert torch.allclose(b(x), (w * seq).sum(1), atol=1e-5)


def test_last_pool_uses_both_directions_final_states(dev):
    """'last' is h_n, not seq[:, -1] — the backward half must differ."""
    b = Branch(pool="last").to(dev).eval()
    x = torch.randn(3, C.N_CH, C.EPOCH_LEN, device=dev)
    with torch.no_grad():
        h = b.cnn(x).permute(0, 2, 1)
        seq, (h_n, _) = b.lstm(h)
        got = b(x)
        assert torch.allclose(got, torch.cat([h_n[0], h_n[1]], 1), atol=1e-5)
        assert torch.allclose(got[:, :64], seq[:, -1, :64], atol=1e-5)   # forward half agrees
        assert not torch.allclose(got[:, 64:], seq[:, -1, 64:], atol=1e-3)  # backward half does not


def test_unknown_pool_is_rejected():
    with pytest.raises(ValueError, match="pool must be one of"):
        Branch(pool="max")
