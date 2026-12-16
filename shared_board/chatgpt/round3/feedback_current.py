"""R3F. Whole-line current through live CFB gates and mutable links.

Only one slow electrical stimulus per message. This unit does not emit
answer logits, hold a transcript or take any control labels at inference.
"""
from pathlib import Path
import sys

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from route_train import Charge, Recurrent, HOME
from word_eval import Scoped, CFB

DIMS = (130, 808, 808, 404)
DIM = sum(DIMS)
WIDTH = dict(C=95, G=56)


class Modulator(nn.Module):
    """Line-dependent offsets to the existing three gate and link drives."""
    def __init__(self, family):
        super().__init__()
        self.embed = nn.Embedding(65, 24, padding_idx=0)
        cell = Charge if family == "C" else Recurrent
        self.unit = cell(72, WIDTH[family], fast=True)
        self.pool = nn.Linear(WIDTH[family], 14)
        self.stimulus = nn.Linear(24, DIM)
        nn.init.zeros_(self.stimulus.weight)
        nn.init.zeros_(self.stimulus.bias)
        self.register_buffer("limit", torch.cat([torch.full((n,), a)
            for n, a in zip(DIMS, (5., 4., 4., 1.25))]))

    def forward(self, ids):
        x = self.embed(ids).tanh()
        z = torch.zeros_like(x[:, :1])
        taps = torch.cat((x, torch.cat((z, x[:, :-1]), 1),
                          torch.cat((z, z, x[:, :-2]), 1)), 2)
        h, _ = self.unit(taps)
        values = self.pool(h)
        weight = values[:, :, 12:].transpose(1, 2).masked_fill(ids[:, None] == 0, -1e4).softmax(2)
        latent = (weight @ values[:, :, :12]).flatten(1).tanh()
        return self.limit * self.stimulus(latent).tanh()


class Pulse:
    def __init__(self, code, delta):
        self.code = code
        self.delta = delta.split(DIMS, -1)
        self.device = code.device

    def eq(self, v):
        return self.code.eq(v)

    def __len__(self):
        return len(self.code)


class Drive:
    def input_current(self, x):
        return self.signal.index_select(0, x.code)

    def key_current(self, x):
        return self.letter.index_select(0, x.code) + x.delta[-1]

    def control_gates(self, x):
        return [(a, b + x.delta[j] if j < 3 else b) for j, (a, b) in enumerate(self.gates)]


class TeacherStream(Drive, CFB):
    """Unexpanded, differentiable state. Prompts and actual teacher replies."""


class FreeStream(Drive, Scoped):
    """The same biases held until the next statement. R3UR at retrieval."""
    def __init__(self, src, dev, router, modulator):
        super().__init__(src, dev, router)
        self.modulator = modulator

    def initial(self, batch):
        return (*super().initial(batch), self.signal.new_zeros(batch, DIM))

    def message(self, state, indices, ids):
        state[12].index_copy_(0, indices, self.modulator(ids))
        return super().message(state, indices, ids)

    def step(self, x, state, extras=None):
        logits, future, trace = super().step(Pulse(x, state[12]), state[:12])
        return logits, (*future, state[12]), trace


def restore(seed, family, dev):
    net = Modulator(family)
    data = torch.load(HOME / "R3F" / f"{family}{seed}.pt", weights_only=True, map_location="cpu")
    net.load_state_dict(data)
    return net.eval().to(dev)
