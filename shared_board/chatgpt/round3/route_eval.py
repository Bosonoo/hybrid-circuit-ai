"""R3R. The actual v1.1 outputs come from the same single continuous state."""
import argparse
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from route_train import restore, encode, best_match
from long_visit import PEOPLE, Player, weights, make_panel, prompt, visit, save
from map_links import ContextCFB, play, oracle


class Routed(ContextCFB):
    """Eight addresses by 64 ordinary rows. A single read and one state.

    A message event sets one held voltage from the incoming characters.
    All other inputs, including all generated characters, use that voltage.
    Neither a saved lookup nor an external context signal is required.
    """
    def __init__(self, data, dev, selector, local=True):
        super().__init__(data, dev, "X")
        self.router = selector
        self.local = local
        self.scope = torch.arange(512, device=dev)[None, None, :, None] // 64

    def initial(self, batch):
        return (*super().initial(batch), torch.zeros(batch, dtype=torch.long, device=self.dev))

    def message(self, state, indices, ids):
        code = self.router(ids).argmax(-1)
        state[-1].index_copy_(0, indices, code)
        return code

    def step(self, x, state, extras=None):
        logits, new, tape = super().step(x, state[:9], state[-1])
        return logits, (*new, state[-1]), tape

    def write(self, prev, kp, eta, value, reset, extras):
        if not self.local:
            return super().write(prev, kp, eta, value, reset, extras)
        alpha = kp * eta[:, :, None]
        moved = prev + alpha.unsqueeze(-1) * (value.unsqueeze(2) - prev)
        effective = reset[:, :, None, None] * (extras[:, None, None, None] == self.scope)
        return moved + effective * (0.5 - moved)


class Lines:
    """Deliver just-in-time user input. Collect a copy of activations for grading."""
    def __init__(self, panel):
        self.lines = [[r[0] for r in session] for session in panel]
        self.offset = [[-len(prompt(q)) for q in row] for row in self.lines]
        self.codes = [[] for _ in self.lines]

    def __call__(self, player, position, replies, step):
        rows, letters = [], []
        for i, pos in enumerate(position):
            j = len(replies[i])
            if j < len(self.lines[i]) and pos == self.offset[i][j]:
                rows.append(i)
                letters.append(self.lines[i][j])
        if rows:
            dev = player.net.dev
            indices = torch.tensor(rows, device=dev)
            code = player.net.message(player.state, indices, encode(letters, dev))
            for i, y in zip(rows, code.tolist()):
                self.codes[i].append(y)


def topic_score(panel, codes):
    expected = oracle(panel)  # scoring after termination only
    table = torch.zeros(7, 8, dtype=torch.int64)
    for actual, chosen in zip(expected, codes, strict=True):
        for i, j in zip(actual, chosen, strict=True):
            table[i, j] += 1
    order = best_match(table)
    return dict(table=table.tolist(), total=int(table.sum()), mapping=order,
                hits=sum(int(table[j, k]) for j, k in enumerate(order)))


@torch.inference_mode()
def test(net, panel):
    observer = Lines(panel)
    game = Player(net, len(panel))
    metrics = visit(game, panel, hook=observer)
    metrics["topic"] = topic_score(panel, observer.codes)
    return metrics


def verdict(v, reference):
    p, a = v["percent"], reference["percent"]
    return dict(name=p["name"] >= 85, unknown=p["unknown"] >= 90,
                late=p["late"] >= 80,
                **{k: p[k] >= a[k] - 5 for k in ["draw", "count", "cup", "lamp"]})


def verify(seed):
    paths = [HERE / "results/R3R" / f"{f}{seed}_fit.json" for f in "CG"]
    c, g = [json.loads(p.read_text()) for p in paths]
    assert c["training"] == g["training"]
    assert abs(c["parameters"] / g["parameters"] - 1) < .01


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, nargs="+", default=[1, 2, 3])
    args = p.parse_args()
    torch.set_num_threads(1)
    panel = make_panel(728107, people=PEOPLE[24:])
    for seed in args.seed:
        verify(seed)
        state = weights(seed)
        comparison = play(state, panel, None, "A", args.device)
        record = dict(seed=seed, panel=728107, A=comparison)
        for mode in ("C", "G", "C_global"):
            router = restore(seed, mode[0], args.device)
            net = Routed(state, args.device, router, local=mode != "C_global")
            scores = test(net, panel)
            scores["marks"] = verdict(scores, comparison)
            record[mode] = scores
            save(f"results/R3R/visit_{seed}.json", record)
            print("saved", seed, mode, flush=True)


if __name__ == "__main__":
    main()
