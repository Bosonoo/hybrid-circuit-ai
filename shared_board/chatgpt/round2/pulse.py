"""One event-driven model with a slow message step and a fast reply step.

C uses matched complementary links, bounded gate signals and the exact RC
step. G replaces voltage layers with GRUs. The two arms share the memory
rule and the word interface, not parameters or state. No assigned addresses.
"""
import math
from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F

from lessons import Q, W, L

D, LOCAL, HEADS, BANKS, KEYS = 64, 96, 6, 2, 32
CONTENT = W * L + D + 1
SENSE = 3 * D + 8
MESSAGE = HEADS * D + LOCAL
RETURN = BANKS * (D + 8)


def scan(a, b, v):
    """Prefix of v' = a*v+b, inclusive, along axis 1."""
    i = 1
    while i < a.shape[1]:
        b = torch.cat((b[:, :i], b[:, i:] + a[:, i:] * b[:, :-i]), 1)
        a = torch.cat((a[:, :i], a[:, i:] * a[:, :-i]), 1)
        i *= 2
    return a * v[:, None] + b


class Charge(nn.Module):
    """Differential representation x=2V-1 of physical voltages in [0,1].

    At each connection the two complementary gate rails are (1+x)/2
    and (1-x)/2. The corresponding conductances to a supply are
    g*(1+tanh(w)) and g*(1-tanh(w)). Both are nonnegative. Their sum
    after gating is g*(1+tanh(w)*x). Ground has its own w. One bias pair
    supplies a small rest drive. All circuits start at the midpoint.
    """
    def __init__(self, source, width, feedback=False, fast=False):
        super().__init__()
        self.width, self.feedback = width, feedback
        m = source + width if feedback else source
        self.n = m
        self.logit_g = nn.Parameter(torch.randn(width, m) * .45)
        self.pair = nn.Parameter(torch.randn(2, width, m) * .8)
        self.rest = nn.Parameter(torch.randn(2, width) * .1)
        self.log_speed = nn.Parameter(torch.linspace(-.05, 1.7, width) if fast
                                      else torch.linspace(-1.8, 1.6, width))
        self.sharp = nn.Parameter(torch.zeros(width))

    def physical(self):
        g = self.logit_g.sigmoid() / self.n
        # Writing this factorization as a signed product cancels equal
        # common-mode current analytically. No individual link is negative.
        w = (g[None] * self.pair.tanh()).flatten(0, 1)
        base = g.sum(-1)[None] + self.rest.sigmoid() / math.sqrt(self.n)
        speed = self.log_speed.clamp(-6, 5).exp()
        slope = (3.8 * math.sqrt(self.n)) * self.sharp.clamp(-2, 2).exp()
        return w, base.flatten(), speed, slope

    @staticmethod
    def affine(gates, params):
        w, bias, speed, _ = params
        high, low = F.linear(gates, w, bias).chunk(2, -1)
        total = high + low
        hold = torch.exp(-total * speed)
        return hold, (1 - hold) * ((high - low) / total)

    def forward(self, gates, initial=None, params=None):
        if initial is None:
            initial = gates.new_zeros(gates.shape[0], self.width)
        params = self.physical() if params is None else params
        slope = params[3]
        if self.feedback:
            v = initial
            seq = []
            for x in gates.unbind(1):
                a, b = self.affine(torch.cat((x, (v * slope).tanh()), -1), params)
                v = a * v + b
                seq.append(v)
            rows = torch.stack(seq, 1)
        else:
            a, b = self.affine(gates, params)
            rows = scan(a, b, initial)
        return (rows * slope).tanh(), rows[:, -1]


class Recurrent(nn.Module):
    def __init__(self, source, width, **_):
        super().__init__()
        self.width = width
        self.gru = nn.GRU(source, width, batch_first=True)

    def physical(self):
        return None

    def forward(self, gates, initial=None, params=None):
        x, h = self.gru(gates, None if initial is None else initial[None].contiguous())
        return x, h[0]


def update(keys, beta, value, m=None, save=False):
    """Exact delta updates in parallel during practice and online for one turn.

    B,banks,T,key and B,banks,T,content. Write the mismatch along the
    normalized key. Read *after* writing. No step sees a later value.
    """
    if keys.shape[2] == 1:
        if m is None:
            m = keys.new_zeros(*keys.shape[:2], keys.shape[-1], value.shape[-1])
        change = beta * (value - keys @ m)
        m = m + keys.transpose(-1, -2) @ change
        return keys @ m, m if save else None
    gram = keys @ keys.transpose(-1, -2)
    lower = (beta * gram).tril(-1)
    old = keys @ m if m is not None else 0.
    z = beta * (value - old)
    # (I+lower)^(-1) by nilpotent doubling.
    z = z - lower @ z
    steps = 2
    while steps < keys.shape[2]:
        lower = lower @ lower
        z = z + lower @ z
        steps *= 2
    out = old + gram.tril() @ z
    new = None
    if save:
        new = keys.transpose(-1, -2) @ z
        if m is not None:
            new = new + m
    return out, new


class State(NamedTuple):
    voltage: torch.Tensor
    matrix: torch.Tensor


class Turn(NamedTuple):
    context: torch.Tensor
    spelling: torch.Tensor
    state: State
    key: torch.Tensor
    write: torch.Tensor
    select: torch.Tensor


class Pulse(nn.Module):
    """One slow feedback circuit and two word-rate layers of the same model."""
    def __init__(self, arm, n_in, n_out, widths):
        super().__init__()
        self.arm, self.widths = arm, tuple(widths)
        local, hidden, first, last = self.widths
        self.n_in, self.n_out = n_in, n_out
        layer = Charge if arm == "C" else Recurrent
        self.wires = nn.Embedding(n_in, D, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(Q, 8) * .6)
        self.listen = layer(SENSE, local, fast=True)
        self.focus = nn.Linear(local, HEADS + BANKS)
        self.think = layer(HEADS * D + local, hidden, feedback=True, fast=True)
        self.plastic = nn.Linear(hidden, BANKS * (KEYS + 1))
        self.speak = layer(hidden + RETURN + D, first)
        self.emit = layer(first + D + hidden, last)
        self.choice = nn.Linear(last, n_out + BANKS)
        with torch.no_grad():
            self.plastic.bias.reshape(BANKS, -1)[:, -1].fill_(.6)
            self.plastic.bias.reshape(BANKS, -1)[:, :-1].normal_(0., .23)
            self.choice.bias[-BANKS:].fill_(1.)

    def physical(self):
        return [m.physical() for m in (self.listen, self.think, self.speak, self.emit)]

    def start(self, n):
        zero = self.pos.new_zeros
        return State(zero(n, self.widths[1]), zero(n, BANKS, KEYS, CONTENT))

    def encode(self, q, weights):
        # q: batch, turns, tokens, [vocabulary wire, output id (ignored), literal codes].
        batch, steps = q.shape[:2]
        raw = q.flatten(0, 1)
        ids = raw[..., 0].long()
        x = self.wires(ids).tanh()
        stub = torch.zeros_like(x[:, :1])
        window = torch.cat((torch.cat((stub, x[:, :-1]), 1), x, torch.cat((x[:, 1:], stub), 1),
                            self.pos.tanh()[None].expand(x.shape[0], -1, -1)), -1)
        z = self.listen(window, params=weights[0])[0]
        valid = ids.ne(0)
        logits = self.focus(z).transpose(1, 2)
        attention = logits.masked_fill(~valid[:, None], -1.e4).softmax(-1)
        alpha, sel = attention.split((HEADS, BANKS), 1)
        pooled = (alpha @ x).flatten(1)
        mean = (z * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        msg = torch.cat((pooled, mean), -1).reshape(batch, steps, -1)
        # Select an analog mixture of raw letters, word gates and a unit rail.
        # Scatter avoids materializing a large per-token one-hot matrix.
        codes = raw[..., 2:].long().transpose(1, 2)
        index = codes[:, None].expand(-1, BANKS, -1, -1)
        letters = x.new_zeros(x.shape[0], BANKS, W, L)
        letters = letters.scatter_add(-1, index, sel[:, :, None].expand(-1, -1, W, -1))
        content = torch.cat((letters.flatten(2), sel @ x, torch.ones_like(sel[..., :1])), -1)
        return msg, content.reshape(batch, steps, BANKS, -1).transpose(1, 2), sel

    def hear(self, q, state=None, weights=None, save=False):
        weights = self.physical() if weights is None else weights
        msg, value, sel = self.encode(q, weights)
        h, voltage = self.think(msg, None if state is None else state.voltage, weights[1])
        b, t = h.shape[:2]
        key, gate = self.plastic(h).reshape(b, t, BANKS, KEYS + 1).transpose(1, 2).split((KEYS, 1), -1)
        key, rate = F.normalize(key, dim=-1), gate.sigmoid()
        read, matrix = update(key, rate, value, None if state is None else state.matrix, save)
        read = read.transpose(1, 2).reshape(b * t, BANKS, CONTENT)
        spelling, meaning, level = read.split((W * L, D, 1), -1)
        # The unit rail is learned evidence about previous writes, not an oracle flag.
        returned = torch.cat((meaning, level.expand(-1, -1, 8)), -1).flatten(1).tanh()
        return Turn(torch.cat((h.flatten(0, 1), returned), -1),
                    spelling.reshape(b * t, BANKS, W, L),
                    State(voltage, matrix), key, rate, sel)

    def say(self, context, prev, weights, word_state=(None, None)):
        p = self.wires(prev).tanh()
        ctx = context[:, None].expand(-1, p.shape[1], -1)
        x, a = self.speak(torch.cat((p, ctx), -1), word_state[0], weights[2])
        z, b = self.emit(torch.cat((x, p, ctx[..., :self.widths[1]]), -1), word_state[1], weights[3])
        return self.choice(z), (a, b)

    def logprob(self, turn, gold, weights):
        # Marginalize over the dictionary and every spelling source.
        # No one labels when a spelling source should be used.
        previous = F.pad(gold[:, :-1, 0].long(), (1, 0), value=2)
        logits, _ = self.say(turn.context, previous, weights)
        prob = F.log_softmax(logits, -1)
        out = gold[..., 1].long()
        plain = prob.gather(-1, out.clamp_min(0)[..., None]).squeeze(-1)
        plain = plain.masked_fill(out < 0, -1.e5)
        raw = F.log_softmax(16. * turn.spelling, -1).permute(0, 2, 3, 1)
        ix = gold[..., 2:].long().transpose(1, 2)[..., None].expand(-1, -1, -1, BANKS)
        chars = raw.gather(2, ix).transpose(1, 2)
        # Score letters up to and including the null terminator. Spelling
        # cannot emit punctuation or the special end-of-reply wire.
        code = gold[..., 2:]
        mask = F.pad(code[..., :-1].ne(0).cumprod(-1), (1, 0), value=1)
        via = (chars * mask[..., None]).sum(2) + prob[..., -BANKS:]
        via = via.masked_fill(code[..., 0, None].eq(0), -1.e5)
        return torch.logsumexp(torch.cat((plain[..., None], via), -1), -1)

    def forward(self, rows):
        weights = self.physical()
        turn = self.hear(rows[:, :, :Q], weights=weights)
        gold = rows[:, :, Q:].flatten(0, 1)
        lp = self.logprob(turn, gold, weights)
        keep = gold[..., 0].ne(0)
        return -(lp * keep).sum() / keep.sum()


def count(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def sizes(ni, no):
    """Solve for matched active parameter counts before training, without dummy parameters."""
    c = (LOCAL, 192, 256, 192)

    def number(arm, dims):
        local, hidden, first, last = dims
        shared = ni * D + Q * 8 + (local + 1) * (HEADS + BANKS)
        shared += (hidden + 1) * BANKS * (KEYS + 1) + (last + 1) * (no + BANKS)
        layers = [(SENSE, local), (HEADS * D + local, hidden),
                  (hidden + RETURN + D, first), (first + D + hidden, last)]
        if arm == "C":
            return shared + sum((3 * (x + (y if i == 1 else 0)) + 4) * y
                                for i, (x, y) in enumerate(layers))
        return shared + sum(3 * (x + y + 2) * y for x, y in layers)

    n = number("C", c)
    choices = [(i, j, k, l) for i in (80, 88, 96) for j in range(152, 201, 8)
               for k in range(160, 249, 8) for l in range(136, 193, 8)]
    g = min(choices, key=lambda x: (round(abs(number("G", x) / n - 1), 3),
                                     sum((a / b - .9)**2 for a, b in zip(x, c))))
    assert abs(number("G", g) / n - 1) <= .01
    return dict(C=c, G=g)


def build(arm, codec, seed, device):
    ni, no = len(codec.inp), len(codec.lex)
    dims = sizes(ni, no)
    torch.manual_seed(seed)
    return Pulse(arm, ni, no, dims[arm]).to(device)
