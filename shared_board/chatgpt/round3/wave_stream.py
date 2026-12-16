"""R3LR. A pulse excites the two existing input terminals of a live circuit."""
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from wave_fit import PAD, TIME, envelope
from word_eval import Scoped
from route_eval import Lines


class Input:
    def __init__(self, code, channel, use):
        self.code = code
        self.channel = channel
        self.use = use[:, None]
        self.device = code.device

    def __len__(self):
        return len(self.code)

    def eq(self, v):
        return self.code.eq(v)


class WaveRead(Scoped):
    """The waveform exists only during this user line. No answer channel.

    previous index and question scope belong to the same state as the
    charge. The previous link read, pending key and cells are left intact.
    """
    def __init__(self, data, dev, selector, listener):
        super().__init__(data, dev, selector)
        self.listener = listener

    def initial(self, n):
        return (*super().initial(n), torch.zeros(n, dtype=torch.bool, device=self.dev),
                torch.zeros(n, dtype=torch.long, device=self.dev),
                self.signal.new_zeros(n, TIME, PAD+1))

    def message(self, state, indices, ids):
        accept, volts, preferred = self.listener.infer(ids)
        choice = torch.where(accept, preferred, self.router(ids).argmax(-1))
        state[9].index_copy_(0, indices, choice)
        state[12].index_copy_(0, indices, accept)
        state[13].index_fill_(0, indices, 0)
        state[14].index_copy_(0, indices, volts * accept[:, None, None])
        return choice

    def key_current(self, x):
        return torch.where(x.use, x.channel @ self.letter, self.letter.index_select(0, x.code))

    def input_current(self, x):
        return torch.where(x.use, x.channel @ self.signal, self.signal.index_select(0, x.code))

    def step(self, x, state, extras=None):
        on, t, wave = state[12:]
        active = on & x.ne(0)
        index = torch.arange(len(x), device=x.device)
        pulse = wave[index, t.clamp(max=TIME-1)]
        hold = torch.where(active, (t>=TIME) | (pulse[:, PAD] >= .5), x.eq(PAD))
        mask = hold[:, None]
        # PAD never represents a real newline. An idle substep neither
        # writes through the previous key nor advances the previous key.
        code = x.clamp_max(PAD-1)
        drive = pulse[:, :PAD]
        driver = Input(code, drive / drive.sum(1, keepdim=True).clamp_min(1e-7), active)
        live = (*state[:7], torch.where(mask, 0., state[7]), *state[8:12])
        score, next_state, trace = super().step(driver, live)
        new = list(next_state)
        for i in (0, 1, 2, 3, 4, 5, 7, 8):
            new[i] = torch.where(mask, state[i], new[i])
        # Keep a pending write in its original context through a hold.
        for i in (10, 11):
            new[i] = torch.where(hold, state[i], new[i])
        score = torch.where(mask, self.beta * state[5], score)
        wave = wave * active[:, None, None]
        return score, (*new, active, torch.where(active, t+1, 0), wave), trace


class WaveLines(Lines):
    prompt = staticmethod(envelope)

    def __init__(self, panel):
        super().__init__(panel)
        self.offset = [[-len(self.prompt(q)) for q in row] for row in self.lines]
