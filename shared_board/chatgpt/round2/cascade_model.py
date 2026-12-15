"""CA1. A recurrent circuit with and without local link memory, plus a GRU."""
import torch
from torch import nn
from cascade_data import INPUT

WIDTH = 80
CONTROL = 58
KINDS = ("C", "F", "G")


class Cascade(nn.Module):
    """Voltage is differential, so its physical value is (1+v)/2."""
    def __init__(self, remember):
        super().__init__()
        self.remember = remember
        self.width = n = WIDTH
        self.project = nn.Parameter(torch.randn(n, INPUT) * .72)
        self.weight = nn.Parameter(torch.randn(n, n) * .27)
        self.area = nn.Parameter(torch.randn(n, n) * .46)
        self.clock = nn.Parameter(torch.linspace(-1.8, .8, n))
        self.gain = nn.Parameter(torch.full((n,), -.28))
        self.divider = nn.Parameter(torch.full((n,), .14))
        self.answer = nn.Linear(n, 3)

    def zero(self, x):
        v = x.new_zeros((len(x), self.width))
        m = x.new_zeros((len(x), self.width, self.width)) if self.remember else None
        return v, m

    def physical(self):
        # Sum of source conductances plus sensor conductance is 1 per
        # receiver. A convex combination on each edge selects normal or
        # inverted rails. Load is independent of the memory on that edge.
        w = self.weight.tanh()
        share = self.divider.sigmoid()
        g = self.area.softmax(1) * share[:, None]
        fixed = g * w
        variable = g * (1. - w.abs())
        # Unit time, 1/C = softplus(-clock), so exp(-1/C)=sigmoid(clock).
        return (self.clock.sigmoid(), 2. + 15. * self.gain.sigmoid(),
                1. - share, fixed, variable)

    def drive(self, x):
        return (x @ self.project.T).tanh()

    def read(self, state, params):
        return self.answer((state[0] * params[1]).tanh())

    def step(self, state, sensor, params, cut=None, record=None):
        v,m = state
        keep, gain, div, fixed, variable = params
        sent = (gain * v).tanh()
        if cut or record is not None:
            coeff = fixed if m is None else fixed + variable * m
            paths = coeff * sent[:, None, :]
            if cut:
                score = paths.abs() if cut=="strong" else torch.rand_like(paths)
                count = self.width // 10
                paths = paths.scatter(2, score.topk(count, dim=2).indices, 0.)
            recurrent = paths.sum(2)
            if record is not None:
                record.append(paths)
        elif m is None:
            recurrent = sent @ fixed.T
        else:
            recurrent = torch.bmm(fixed + variable * m, sent[:, :, None]).squeeze(-1)
        target = sensor * div + recurrent
        z = keep * v + (1. - keep) * target
        if m is not None:
            # Local transient current at the two endpoints. Co-flow favours
            # noninverting rails, counterflow favours inverting rails.
            u = (4. * (target - v)).tanh()
            event = .42 * u.unsqueeze(2) * u.unsqueeze(1)
            m = .995 * (1. - event.abs()) * m + event
        return z,m

    def forward(self, x):
        p = self.physical()
        s = self.zero(x[0])
        for e in self.drive(x).unbind(0):
            s = self.step(s, e, p)
        return self.read(s, p)


class Control(nn.Module):
    def __init__(self):
        super().__init__()
        self.width = CONTROL
        self.rnn = nn.GRU(INPUT, self.width)
        self.answer = nn.Linear(self.width, 3)

    def zero(self, x):
        return x.new_zeros(len(x), self.width), None

    def physical(self):
        return ()

    def drive(self, x):
        return x

    def read(self, state, params):
        return self.answer(state[0])

    def step(self, state, sensor, params, cut=None, record=None):
        assert not cut and record is None
        return self.rnn(sensor[None], state[0][None])[1].squeeze(0), None

    def forward(self, x):
        return self.answer(self.rnn(x)[1][0])


def make(kind, seed):
    assert kind in KINDS and seed in (1, 2, 3)
    torch.manual_seed(202615 + seed)
    return Control() if kind == "G" else Cascade(kind=="C")
