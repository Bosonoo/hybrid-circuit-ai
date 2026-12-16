"""R3I. Internal command charge and a trajectory-driven contact current."""
from pathlib import Path
import sys

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
R2 = HERE.parent / "round2"
sys.path.insert(0, str(R2))
from pulse import Charge, Recurrent
from lessons import L, W, ALPHABET

WIDTHS = dict(C=(64, 64, 32), G=(56, 64, 24))


class MotorIntent(nn.Module):
    """Command voltage advances on user events. Contact updates on hand ticks.

    No question list, target or prior utterance is available in this unit.
    It connects to the existing B1 motor currents in intent_live.py.
    """
    def __init__(self, arm):
        super().__init__()
        unit = Charge if arm == "C" else Recurrent
        t, c, p = WIDTHS[arm]
        self.c, self.p = c, p
        self.n = c + p + 7
        self.register_buffer("letters", torch.tensor([ALPHABET.index(ch.lower()) for ch in ALPHABET]))
        self.register_buffer("radii", torch.tensor([.25, .50, .75, 1., 1.5, 2.5, 6., 16.]))
        self.embed = nn.Embedding(L, 12, padding_idx=0)
        self.token = unit(W*12, t, fast=True)
        self.pick = nn.Linear(t, 4)
        self.request = unit(4*t, c, feedback=True, fast=True)
        self.action = nn.Linear(c, 7)
        self.pressure = unit(24, p, fast=True)
        self.potential = nn.Linear(p, 1)

    def listen(self, ids, v=None):
        # N users, T messages, 16 tokens, 16 raw letters.
        ids = self.letters[ids.long()]
        n, t, length, _ = ids.shape
        word = self.embed(ids).tanh().flatten(-2)
        event = word.reshape(n*t*length, 1, -1)
        hidden, _ = self.token(event.expand(-1, 2, -1).contiguous())
        evidence = hidden[:, -1].reshape(n*t, length, -1)
        score = self.pick(evidence).transpose(1, 2)
        quiet = ids.eq(0).all(-1).reshape(n*t, 1, length)
        selected = score.masked_fill(quiet, -1.e4).softmax(-1) @ evidence
        charge, v = self.request(selected.reshape(n, t, -1), v)
        return self.action(charge), v

    def contact(self, distance, visible, v=None, params=None):
        local = (distance / self.radii).tanh()
        mass = visible.expand_as(local)
        inputs = torch.cat((local, 2*mass - 1, mass*(1-local)), -1)
        activity, v = self.pressure(inputs, v, params)
        return self.potential(activity).squeeze(-1), v

    def start(self, n):
        rest = self.embed.weight.new_zeros(n, self.n)
        # Resting current yields to the continuing visual and pen systems.
        rest[:, self.c] = 1.
        return rest

    def advance(self, ids, prev):
        z, _, pressure = prev.split((self.c, 7, self.p), -1)
        raw, v = self.listen(ids, z)
        gate, hue = raw[:, 0].split((4, 3), -1)
        select = (2.5*gate).softmax(1)
        colour = (2.5*hue).softmax(1)
        # A newly accepted action discharges the transient contact trace.
        return torch.cat((v, select, colour, pressure*select[:, :1]), -1)
