"""The WRITEBACK transition, with a supplied seven-tick symbol clock.

The 32-channel pen writes once at the first feedback token. It is read
immediately and through the next request. No feedback address, label,
redirect signal, learned stopping time or access to other trials.
"""
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import book_cell as b
import grover_run as base

D = 32


class SingleWrite(nn.Module):
    def __init__(self):
        super().__init__()
        self.contacts = nn.Linear(D, D, bias=False)
        self.lag = nn.Parameter(torch.linspace(-2., 2., D))
        self.update = nn.Linear(D, 2*D)
        self.attend = nn.Linear(D, D)
        self.send = nn.Linear(D, D, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.contacts.weight, std=1./math.sqrt(D))
            nn.init.normal_(self.update.weight, std=1./math.sqrt(D))
            nn.init.zeros_(self.update.bias)
            self.update.bias[D:].copy_(torch.linspace(-4., -.5, D))
            nn.init.normal_(self.attend.weight, std=.5/math.sqrt(D))
            nn.init.zeros_(self.attend.bias)
            nn.init.zeros_(self.send.weight)
        assert b.count(self) == 5248

    def contact(self, drive):
        return self.contacts(b.norm(drive))

    def write(self, marker, answer):
        mix = answer + self.lag.sigmoid()*(marker - answer)
        target, rate = self.update(mix).chunk(2, -1)
        return rate.sigmoid()*target.tanh()

    def forward(self, c, value):
        return self.send((1. + self.attend(c).tanh())*value[:, None, :])


def drive(core, tokens):
    return core.embedding(tokens)*math.sqrt(D)


def read(core, z):
    return F.linear(b.norm(z[:, -1]), core.embedding.weight[1:24])


def advance(core, hidden, x):
    """The reference embedding has index zero but NEVER resets the circuit."""
    active = torch.zeros((*x.shape[:2], 1), device=x.device, dtype=torch.bool)
    result = []
    for layer, pair in zip(core.layers, hidden, strict=True):
        x, out = layer(x, pair, active)
        result.append(out)
    return read(core, x), tuple(result)


def write(core, pen, marker, answer):
    """Marker and answer are embedding indices, one per history."""
    last = pen.contact(drive(core, marker))
    feedback = drive(core, answer[:, None])
    current = pen.contact(feedback)
    value = pen.write(last, current[:, 0])
    return value, feedback, current


def second(core, pen, hidden, marker, answer, request, dry=False):
    """Four ticks in one call, historically aligned feedback first.

    The full request is present for efficient fitting. The write depends
    only on the preceding marker and feedback symbol. Each subsequent
    input path is instantaneous and each layer scans left to right.
    """
    value, feedback, current = write(core, pen, marker, answer)
    prompt = drive(core, request)
    x = torch.cat((feedback, prompt), dim=1)
    if not dry:
        c = torch.cat((current, pen.contact(prompt)), dim=1)
        x = x + pen(c, value)
    return advance(core, hidden, x)[0]


def commit(core, pen, hidden, marker, answer):
    """Consume only the feedback tick. Retain the two layers AND the field."""
    value, feedback, current = write(core, pen, marker, answer)
    tail = advance(core, hidden, feedback + pen(current, value))[1]
    return tail, value


def follow(core, pen, tail, value, request):
    prompt = drive(core, request)
    x = prompt + pen(pen.contact(prompt), value)
    return advance(core, tail, x)[0]


def verdict(z):
    assert torch.isfinite(z).all()
    top = z.double().topk(2, dim=1).values
    gap = top[:, 0] - top[:, 1]
    winner = z.argmax(dim=1)
    scored = torch.where(gap > 1.e-6, winner, -1)
    return winner, scored, gap


def model(core, seed):
    assert isinstance(core, base.Small) and seed in (1, 2, 3)
    core.requires_grad_(False).eval()
    torch.manual_seed(616410 + seed)
    pen = SingleWrite()
    assert b.count(core) == 0 and sum(x.numel() for x in core.parameters()) == 22144
    return pen
