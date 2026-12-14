"""N1. Fit a static readout of the learned key from the circuit's own fast changes.

No string matching, topic labels, assigned addresses or answer targets
inside the network. Every ordinary and personal request takes the same
transition. The extra connections exist on every message. Their initial
weights are zero. The in-session delta rule is unchanged except that
the previous prediction includes the static contribution.
"""
import torch
import torch.nn.functional as F

from lessons import W, L, Codec
from pulse import Pulse, Turn, State, D, KEYS, BANKS, CONTENT, sizes, update


def basis(k):
    return F.normalize(torch.cat((k, -k), -1).relu().square(), dim=-1)


class SlowPulse(Pulse):
    def __init__(self, arm, c):
        ni, no = len(c.inp), len(c.lex)
        super().__init__(arm, ni, no, sizes(ni, no)[arm])
        self.slow = torch.nn.Parameter(torch.zeros(BANKS, 2*KEYS, CONTENT))

    def hear(self, q, state=None, weights=None, save=False):
        weights = self.physical() if weights is None else weights
        msg, value, sel = self.encode(q, weights)
        h, voltage = self.think(msg, None if state is None else state.voltage, weights[1])
        b, t = h.shape[:2]
        key, gate = self.plastic(h).reshape(b, t, BANKS, KEYS + 1).transpose(1, 2).split((KEYS, 1), -1)
        key, rate = F.normalize(key, dim=-1), gate.sigmoid()
        prior = basis(key) @ self.slow
        read, matrix = update(key, rate, value - prior, None if state is None else state.matrix, save)
        read = (read + prior).transpose(1, 2).reshape(b * t, BANKS, CONTENT)
        spelling, meaning, level = read.split((W * L, D, 1), -1)
        returned = torch.cat((meaning, level.expand(-1, -1, 8)), -1).flatten(1).tanh()
        return Turn(torch.cat((h.flatten(0, 1), returned), -1),
                    spelling.reshape(b * t, BANKS, W, L),
                    State(voltage, matrix), key, rate, sel)

    @torch.no_grad()
    def sleep(self, fast, rehearsal, unrelated):
        """Ridge fit predicting the missing drive on the current model's own keys.

        A separate least-squares system for each bank. No targets from the
        user's dialogue or the reference answers. The teaching signal is
        entirely in the state before sleep.
        """
        assert fast.shape == (1, BANKS, KEYS, CONTENT)
        def keys(x):
            return self.hear(x).key.squeeze(2).transpose(0, 1).double()
        k = keys(rehearsal)
        x = basis(k)
        controls = basis(keys(unrelated))
        target = k @ fast[0].double()
        xx = x.transpose(1, 2) @ x + .15 * (controls.transpose(1, 2) @ controls)
        xx = xx + .02 * torch.eye(2*KEYS, dtype=xx.dtype, device=xx.device)
        dw = torch.linalg.solve(xx, x.transpose(1, 2) @ target)
        assert dw.isfinite().all()
        self.slow.add_(dw.float())
        return dict(rms_before=float(target.square().mean().sqrt()),
                    rms_after=float((x @ dw - target).square().mean().sqrt()),
                    control_change=float((controls @ dw).square().mean().sqrt()))
