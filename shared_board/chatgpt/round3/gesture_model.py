"""R3G. One transition from three-patch RGB and a letter line to eye, word and pen."""
from collections import namedtuple
import math

import torch
from torch import nn
from torch.nn import functional as F

from gesture_world import SIDE, LANG, LEVELS

H, ROW, CELL = 4, 64, 24
Readout = namedtuple("Readout", "point reverse pen")
ARMS = [family + key + clock for family in "CG" for key in "FP" for clock in "SE"]


class Unit(nn.Module):
    """Two internal substeps from rest at a sensory event.

    C uses u=2V-1. Given input x in [-1,1], the two conductances per
    channel are g*(1+w*x), nonnegative with |w|<=1. Exact integration
    over two equal intervals gives the response below. G uses a GRU
    with two substeps instead. Only the shared link state spans events.
    """
    def __init__(self, family, inputs, width):
        super().__init__()
        self.family = family
        self.inputs = inputs
        if family == "G":
            self.gru = nn.GRUCell(inputs, width)
        else:
            self.g = nn.Parameter(.35 * torch.randn(width, inputs))
            self.swing = nn.Parameter(.8 * torch.randn(2, width, inputs))
            self.rest = nn.Parameter(.1 * torch.randn(2, width))
            self.speed = nn.Parameter(torch.zeros(width))
            self.slope = nn.Parameter(torch.zeros(width))

    def forward(self, values):
        x = values.reshape(-1, self.inputs)
        if self.family == "G":
            v = self.gru(x)
            y = self.gru(x, v)
        else:
            g = self.g.sigmoid() / self.inputs
            scale = math.sqrt(self.inputs)
            conduct = (g.unsqueeze(0) * self.swing.tanh()).flatten(0, 1)
            bias = g.sum(1) + self.rest.sigmoid() / scale
            up, down = F.linear(x, conduct, bias.flatten()).chunk(2, 1)
            total = up + down
            capture = -torch.expm1(-2 * total * self.speed.clamp(-4, 4).exp())
            v = capture * (up - down) / total.clamp_min(1e-8)
            y = torch.tanh(v * (3.8 * scale) * self.slope.clamp(-2, 2).exp())
        return y.reshape(*values.shape[:-1], -1)


class Gesture(nn.Module):
    def __init__(self, arm):
        super().__init__()
        assert arm in ARMS
        self.arm = arm
        family = arm[0]
        self.eye = nn.Sequential(Unit(family, SIDE * SIDE * 3, 96 if family == "C" else 85),
                                 nn.Linear(96 if family == "C" else 85, 65))
        self.letters = nn.Embedding(32, 8, padding_idx=0)
        self.control = nn.Sequential(Unit(family, LANG * 8, 32 if family == "C" else 29),
                                     nn.Linear(32 if family == "C" else 29, H))
        self.register_buffer("abc", torch.eye(32))
        if arm[1] == "P":
            self.left = nn.Linear(64, 32)
            self.right = nn.Linear(32, 32)
        else:
            self.flat = nn.Sequential(nn.Linear(96, 8), nn.Tanh(), nn.Linear(8, 256))
        self.word = nn.Linear(96, H * 7)
        self.log_gain = nn.Parameter(torch.full((H, 1), math.log(8)))
        self.unknown = nn.Parameter(torch.tensor(.2))
        self.temperature = nn.Parameter(torch.tensor(math.log(20.)))
        self.read_letters = nn.Linear(H * 7, 96)
        self.plan = nn.Linear(H * 16, LEVELS * LEVELS)

    def initial(self, b):
        return self.unknown.new_zeros(b, H, ROW, CELL)

    def sense(self, text, rgb):
        b, t = text.shape[:2]
        frames = rgb.reshape(b, t, SIDE, 3, SIDE, 3).transpose(2, 3)
        features = self.eye(frames.flatten(3))
        pool = (3 * features[..., 0]).softmax(-1)
        objects = features[..., 1:].tanh()
        cue = (objects * pool[..., None]).sum(2).view(b, t, H, 16)
        letters = self.letters(text).tanh().flatten(2)
        eta = (self.control(letters) * 2).sigmoid()
        taps = self.abc[text[:, :, -4:-1]].flatten(2)
        gain = self.log_gain.clamp(-1, 4).exp()
        if self.arm[1] == "P":
            first = (self.left(taps[..., :64]).view(b, t, H, 8) * gain).softmax(-1)
            second = (self.right(taps[..., 64:]).view(b, t, H, 8) * gain).softmax(-1)
            key = (first.unsqueeze(-1) * second.unsqueeze(-2)).flatten(3)
        else:
            key = (self.flat(taps).view(b, t, H, ROW) * gain).softmax(-1)
        echo = (self.word(taps) * 3).tanh().view(b, t, H, 7)
        value = torch.cat((cue, echo, torch.ones_like(eta[..., None])), -1)
        return objects, key, eta, value

    def read(self, objects, key, value, memory):
        stored = (key.unsqueeze(-2) @ memory).squeeze(-2)
        signal = stored[..., :16].flatten(-2)
        strength = stored[..., -1].mean(2, keepdim=True)
        unit = lambda v: F.normalize(v, dim=-1, eps=1e-5)
        overlap = (unit(objects) * unit(signal).unsqueeze(2)).sum(-1)
        temp = self.temperature.clamp(1., 4.).exp()
        uncertain = self.unknown.expand_as(strength)
        point = temp * torch.cat((overlap * strength, uncertain), -1)
        # Match the current marked object against all occupied rows to
        # read the associated word in the opposite direction.
        sim = (unit(memory[..., :16]) * unit(value[..., :16]).unsqueeze(-2)).sum(-1)
        address = (temp * sim * memory[..., -1]).softmax(-1)
        remembered = (address.unsqueeze(-2) @ memory[..., 16:23]).squeeze(-2).flatten(-2)
        spell = self.read_letters(remembered).unflatten(-1, (3, 32))
        pen = self.plan(signal).unflatten(-1, (LEVELS, LEVELS))
        return Readout(point, spell, pen)

    def forward(self, signals, start=None, at=-1, intervention="none"):
        # This interface sees exactly three tensors. It receives no task
        # numbers, target coordinates or held-out flags.
        text, rgb, repetitions = signals
        objects, key, eta, value = self.sense(text, rgb)
        write = key * eta.unsqueeze(-1)
        if self.arm[-1] == "S":
            # Multiple samples per current event, no change to its drives.
            write = 1 - (1 - write).pow(repetitions[:, :, None, None])
        # E integrates the same held evidence over one reference interval.
        # One event = one completed user line, including repetitions in new turns.
        state = self.initial(len(key)) if start is None else start
        trajectory = []
        for t, (alpha, v) in enumerate(zip(write.unbind(1), value.unbind(1))):
            if t == at:
                if intervention == "clear":
                    state = torch.zeros_like(state)
                elif intervention == "cross":
                    state = state.roll(len(state)//2, 0)
                else:
                    raise ValueError(intervention)
            trajectory.append(state)
            state = torch.lerp(state, v.unsqueeze(-2), alpha.unsqueeze(-1))
        return self.read(objects, key, value, torch.stack(trajectory, 1)), state


def objective(scores, target, schedule):
    # All three outputs exist on every beat. Only the scorer knows
    # which answer is requested and which pen heights are correct.
    def ce(out, label):
        return F.cross_entropy(out.reshape(-1, out.size(-1)), label.flatten())
    return (ce(scores.point[:, schedule.point], target.point) +
            ce(scores.reverse[:, schedule.reverse], target.reverse) +
            ce(scores.pen[:, schedule.pen], target.pen))


def size(arm):
    with torch.random.fork_rng(devices=[]):
        return sum(p.numel() for p in Gesture(arm).parameters())
