"""R3L. An incoming utterance can establish the charge at the question mark."""
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from question_fit import LENS
from word_eval import Scoped


def physical(frame):
    # Input current is nonnegative and can exceed one. The remaining
    # cell voltages and returned read lie between the two supply rails.
    values = list(frame.split(LENS, 1))
    values[0] = values[0].clamp_min(0)
    for i in (1, 2, 3, 4, 5, 7):
        values[i] = values[i].clamp(0, 1)
    keys = values[6].clamp_min(0).view(-1, 4, 64)
    values[6] = (keys / keys.sum(2, keepdim=True).clamp_min(1.e-7)).flatten(1)
    return values


class Readied(Scoped):
    """One state, with a charge-setting event on completed user input.

    Neither the role inventory nor practice texts are used at runtime. The
    extra bit prevents double-counting the question through its character
    and event input terminals. It is exhausted by the next newline.
    """
    def __init__(self, data, dev, selector, listener):
        super().__init__(data, dev, selector)
        self.listener = listener

    def initial(self, b):
        return (*super().initial(b), torch.zeros(b, dtype=torch.bool, device=self.dev))

    def message(self, state, indices, ids):
        enable, frame, here = self.listener.infer(ids)
        route = torch.where(enable, here, self.router(ids).argmax(-1))
        state[9].index_copy_(0, indices, route)
        state[12].index_copy_(0, indices, enable)
        # Install a pattern, never a stored name or answer. Preserve every
        # live link, changing only the short-lived cells and control signals.
        for i, v in zip((0, 1, 2, 3, 4, 5, 7, 8), physical(frame), strict=True):
            old = state[i].index_select(0, indices)
            state[i].index_copy_(0, indices, torch.where(enable[:, None], v, old))
        past = state[10].index_select(0, indices)
        state[10].index_copy_(0, indices, torch.where(enable, route, past))
        return route

    def step(self, x, state, extras=None):
        # The event was already charged on this question. Do not process
        # the same evidence or write it a second time as individual letters.
        frozen = state[12] & x.ne(0)
        mask = frozen[:, None]
        kp = torch.where(mask, 0., state[7])
        live = (*state[:7], kp, *state[8:12])
        logits, future, record = super().step(x, live)
        changed = list(future)
        for i in (0, 1, 2, 3, 4, 5, 7, 8):
            changed[i] = torch.where(mask, state[i], changed[i])
        score = torch.where(mask, self.beta * state[5], logits)
        return score, (*changed, frozen), record
