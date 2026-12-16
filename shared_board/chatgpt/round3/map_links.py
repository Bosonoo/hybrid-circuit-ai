"""R3M, privileged context controls. This file deliberately knows the task roles."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from long_visit import CFB, Player, weights, make_panel, visit, save, prompt

ROLES = ["dog", "cat", "sister", "brother", "friend", "teacher"]


def oracle(panel):
    """Only for a diagnostic ceiling. Never use as a learned model input."""
    def code(q, a, tag, gap):
        hits = [j + 1 for j, item in enumerate(ROLES) if item in q]
        assert len(hits) <= 1
        return hits[0] if hits else 0
    return [[code(*row) for row in story] for story in panel]


class ContextCFB(CFB):
    def __init__(self, data, dev, mode):
        super().__init__(data, dev)
        self.mode = mode
        self.width = 512 if mode == "X" else 64
        self.rows = torch.arange(64, device=dev).view(1, 1, -1)

    def initial(self, batch):
        base = super().initial(batch)
        if self.width == 64:
            return base
        return (*base[:6], base[6].repeat(1, 8), base[7].repeat(1, 8), base[8])

    def address(self, key, extras):
        index = (self.rows + (64 if self.mode == "X" else 9) * extras[:, None, None]) % self.width
        if self.mode == "J":
            return torch.zeros_like(key).scatter(2, index.expand(-1, 4, -1), key)
        assert self.mode == "X"
        out = key.new_zeros(len(key), 4, self.width)
        return out.scatter(2, index.expand(-1, 4, -1), key)


def hold_context(panel, signals):
    lengths = [[-len(prompt(row[0])) for row in episode] for episode in panel]
    def hook(player, pos, replies, t):
        current = []
        for i, run in enumerate(signals):
            j = len(replies[i])
            if j >= len(run) or pos[i] < lengths[i][j]:
                j -= 1
            current.append(run[j])
        player.extras.copy_(torch.as_tensor(current))
    return hook


@torch.inference_mode()
def play(weights_, panel, signals, mode, dev):
    net = CFB(weights_, dev) if mode == "A" else ContextCFB(weights_, dev, mode)
    extra = torch.zeros(len(panel), dtype=torch.long, device=dev)
    player = Player(net, len(panel), extra)
    return visit(player, panel, hook=None if mode == "A" else hold_context(panel, signals))


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    panel = make_panel(570419)
    signals = oracle(panel)
    for seed in [1, 2, 3]:
        state = weights(seed)
        result = dict(seed=seed, panel=570419)
        for mode in "AJX":
            result[mode] = play(state, panel, signals, mode, dev)
            save(f"results/R3M_{seed}.json", result)
            print(seed, mode, "saved", flush=True)


if __name__ == "__main__":
    main()
