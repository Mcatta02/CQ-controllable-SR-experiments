"""
Parity check of the compiled RNN / LSTM / GRU engine (models/fast_rnn.py) against the original recurrence.

Builds each recurrent network with random weights (no checkpoint needed) and compares, for several batch sizes
and sequence lengths, the output of net.recurrent() before and after models.fast_recurrent.install(). TF32 is
switched off, so differences are float32 rounding only. Needs a CUDA GPU.

  python tests/parity_check_rnn_units.py
"""
import os as _os, sys as _sys  # run from repo root: python tests/<script>.py
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT]

import torch

import models
from models.fast_recurrent import FastRecurrent, install
from models.fast_rnn import FastRNN

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
TOL = 1e-5


def build(unit):
    """Predictor of the paper models: recurrent-LTE, 2 layers, no positional encoding."""
    spec = {"name": "recurrent-lte", "args": {
        "num_pred": 64, "out_dim": 3, "embed_dim": 16, "block_size": 1,
        "rnn_spec": {"name": "recurrent-network", "args": {"num_layers": 2, "rnn_type": {"name": unit, "args": {}}}}}}
    return models.make(spec, args={"in_dim": 64}).cuda().eval()


def main():
    assert torch.cuda.is_available(), "a CUDA GPU is needed (the engine uses CUDA graphs)"
    worst = 0.0
    for unit in ("rnn", "lstm", "gru"):
        torch.manual_seed(0)
        pred = build(unit)
        holder = type("M", (), {})()
        holder.predictor = pred
        net = pred.layer
        token = {B: torch.randn(B, 64, 1, device="cuda") for B in (1, 37, 1500, 5000)}
        with torch.no_grad():
            ref = {(B, T): net.recurrent(token=token[B], num_pred=T) for B in token for T in (1, 4, 16, 64)}
        install(holder, batch_size=5000)
        assert isinstance(net._fast, FastRNN) and not type(net._fast) is FastRecurrent, "wrong engine selected"
        with torch.no_grad():
            for (B, T), r in ref.items():
                for call in range(2):       # first call builds (compiles, captures), second replays the CUDA graph
                    out = net.recurrent(token=token[B], num_pred=T)
                    d = (out - r).abs().max().item()
                    worst = max(worst, d)
                    assert out.shape == r.shape == (B, 12, T), (out.shape, r.shape)
                    assert d <= TOL, f"{unit} B={B} T={T} call={call}: max abs diff {d:.2e} > {TOL}"
        print(f"{unit:5s} ok")
    print(f"PASS  (largest difference {worst:.2e})")


if __name__ == "__main__":
    main()
