"""
models/fast_rnn.py -- fast engine for RecurrentNetwork with RNN / LSTM / GRU units.

Same structure as models/fast_recurrent.py (padded batch sizes, one compiled step,
optional CUDA graph of the whole T-step rollout), with the explicit recurrent state of
these units in place of the attention state. models.fast_recurrent.install() selects
this engine automatically.

The kernel-1 convolutions inside the units are evaluated as matrix products with the
same weights.

These units are supported without positional encoding only, so the rollout is
deterministic.
"""

import torch
import torch.nn.functional as F

import models.speculative as sp
from models.fast_recurrent import FastRecurrent
from models.rnn import GRUBlock, LSTMBlock, RNNBlock


UNITS = (RNNBlock, LSTMBlock, GRUBlock)


def is_rnn_network(net):
    return all(isinstance(layer, UNITS) for layer in net.layers)


def _linear(conv, x):
    """Kernel-1 Conv1d applied to channels-last x [B,1,in]."""
    return F.linear(x, conv.weight[:, :, 0], conv.bias)


def _rnn(layer, x, state):
    (h,) = state
    h = torch.tanh(_linear(layer.layer, torch.cat([x, h], dim=2)))
    return h, (h,)


def _lstm(layer, x, state):
    h, c = state
    i, f, o, g = _linear(layer.layer, torch.cat([x, h], dim=2)).chunk(4, dim=2)
    c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
    h = torch.sigmoid(o) * torch.tanh(c)
    return h, (h, c)


def _gru(layer, x, state):
    (h,) = state
    z, r = _linear(layer.zr_layer, torch.cat([x, h], dim=2)).chunk(2, dim=2)
    z = torch.sigmoid(z)
    n = torch.tanh(_linear(layer.n_layer, torch.cat([x, torch.sigmoid(r) * h], dim=2)))
    h = (1 - z) * h + z * n
    return h, (h,)


# unit type -> (step function, number of state tensors)
_CELLS = {RNNBlock: (_rnn, 1), LSTMBlock: (_lstm, 2), GRUBlock: (_gru, 1)}


class FastRNN(FastRecurrent):
    def __init__(self, net, **kwargs):
        assert all(layer.pos_encoding is None for layer in net.layers), \
            "positional encoding in RNN/LSTM/GRU units is not supported"

        super().__init__(net, **kwargs)

        cells = [(_CELLS[type(layer)][0], layer) for layer in net.layers]

        def body(latent, states):
            """latent [B,1,E] before the causal conv -> next output [B,1,C]."""
            x = net.causal_conv.step(latent)
            new = []
            for (cell, layer), state in zip(cells, states):
                x, state = cell(layer, x, state)
                new.append(state)
            return sp._pw(net.out_layer, x), tuple(new)

        def step(y, states):
            return body(sp._pw(net.input_layer, y), states)

        self.body = body
        self.step_c = torch.compile(step, mode=kwargs.get("compile_mode"))

    def _make_run(self, Bp, T, token_buf, pos_all, zero_y, ones_w):
        net = self.net
        body = self.body
        step_c = self.step_c
        E = net.causal_conv.weight.shape[0]

        def run():
            states = tuple(
                tuple(token_buf.new_zeros(Bp, 1, E) for _ in range(_CELLS[type(layer)][1]))
                for layer in net.layers
            )

            # First prediction, from the token.
            y, states = body(
                sp._pw(net.token_layer, token_buf.transpose(1, 2)),
                states,
            )
            outs = [y]

            # Remaining predictions.
            for _ in range(1, T):
                y, states = step_c(y, states)
                outs.append(y)

            return torch.cat(outs, dim=1)

        return run
