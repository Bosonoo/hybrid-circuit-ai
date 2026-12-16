"""Exact row selection for a one-hot factor, one live bank.

The bank is updated in place. Use clone_state before branching trajectories.
No information is kept on the object between calls, other than model weights.
"""
from pathlib import Path
import json
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stream_cfb import CFB, weights
from route_eval import test, restore
from long_visit import PEOPLE, make_panel, save


def clone_state(st):
    return tuple(v.clone() for v in st)


class Compact(CFB):
    def __init__(self, data, dev, selector):
        super().__init__(data, dev)
        self.router = selector

    def initial(self, batch):
        v = super().initial(batch)
        current = torch.zeros(batch, dtype=torch.long, device=self.dev)
        return (*v[:6], v[6].repeat(1, 8), *v[7:], current, current.clone())

    def message(self, state, indices, ids):
        code = self.router(ids).argmax(-1)
        state[9].index_copy_(0, indices, code)
        return code

    def step(self, x, state, extras=None):
        logits, new, tape = super().step(x, state[:9], state[9:])
        return logits, (*new, state[9], state[9]), tape

    def bank(self, x, state, extras):
        curr, past = extras
        offset = torch.arange(len(x), device=x.device) * 8
        full = state[6].view(-1, 6144)
        active = full.index_select(0, offset + curr)
        previous = full.index_select(0, offset + past)
        local = (*state[:6], active, *state[7:])
        future, tape = super().bank(x, local, (previous, curr == past))
        # First change the rows actually written, then reset the current
        # context. For equal contexts the reset must act on the written value.
        full.index_copy_(0, offset + past, future[0])
        next_rows = torch.where((curr == past)[:, None], future[0], active)
        decay = tape[3][:, :, None]
        next_rows = next_rows.view(-1, 4, 1536)
        next_rows = next_rows + decay * (0.5 - next_rows)
        full.index_copy_(0, offset + curr, next_rows.flatten(1))
        return (state[6], future[1], future[2]), tape

    def write(self, prev, kp, eta, value, reset, extras):
        before = extras[0].view_as(prev)
        alpha = kp * eta[:, :, None]
        return before + alpha.unsqueeze(-1) * (value.unsqueeze(2) - before)


@torch.inference_mode()
def parity():
    torch.set_num_threads(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    panel = make_panel(728107, people=PEOPLE[24:])
    for seed in (1, 2, 3):
        ref = json.loads((HERE / f"results/R3R/visit_{seed}.json").read_text())["C"]
        net = Compact(weights(seed), dev, restore(seed, "C", dev))
        score = test(net, panel)
        pairs = list(zip("".join(ref["outcomes"]), "".join(score["outcomes"]), strict=True))
        result = dict(seed=seed, total=len(pairs), changed=sum(x != y for x, y in pairs), score=score)
        save(f"results/R3V/compact_{seed}.json", result)
        print("saved", seed, flush=True)


if __name__ == "__main__":
    parity()
