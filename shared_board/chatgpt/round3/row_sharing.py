"""R3Q. Allocate a small number of private rows in a shared native link bank."""
from pathlib import Path
import argparse
import json
import random
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stream_cfb import CFB, Player, weights, ABC
from word_eval import run_panels, judge, settings, Scoped
from word_competition import load_competition
from route_train import ROLES
from reference import mixed
from long_visit import PEOPLE, save


def training_cases(seed=432043):
    r = random.Random(seed)
    texts = [[], [], [], []]
    for _ in range(64):
        a, b = r.sample(ROLES, 2)
        u, v = r.sample(PEOPLE[:24], 2)
        flip = r.random() < .5

        def line(role, word):
            q = f"My {role} is called {word}." if flip else f"My {role}'s name is {word}."
            return "Q: " + q + f"\nA: Okay, your {role}'s name is {word}.\n"
        for group, example in zip(texts, [line(a, u), line(a, v), line(b, u), "Q: Hi.\nA: Hello!\n"]):
            group.append(example)
    return [s for g in texts for s in g]


def mixed_text(seed=478927):
    data = mixed(seed, size=64, turns=16, practice=True)
    results = []
    for rows in data:
        text = "".join(f"Q: {q}\nA: {a}\n" for q, a, _, _ in rows)
        for index, name in enumerate(PEOPLE[24:]):
            text = text.replace(name, PEOPLE[index])
        results.append(text)
    return results


def pack(texts, dev):
    n = max(map(len, texts))
    ids = [[ABC[c] for c in s] + [0] * (n - len(s)) for s in texts]
    return torch.tensor(ids, device=dev).T.contiguous(), torch.tensor(list(map(len, texts)), device=dev)


def features(net):
    examples = training_cases()
    x, lengths = pack(examples, net.dev)
    p = Player(net, len(examples))
    end = torch.zeros_like(p.state[6])
    for j, c in enumerate(x.unbind(), 1):
        p(c)
        end = torch.where(lengths[:, None] == j, p.state[6], end)
    a, b, d, h = end.reshape(4, 64, 4, 64, 24).unbind()
    variance = ((a - b).square() + (a - d).square() + .05 * (a - h).square()).mean((0, 3))
    texts = mixed_text()
    x, lengths = pack(texts, net.dev)
    p = Player(net, len(texts))
    freq = torch.zeros(4, 64, device=net.dev)
    for j, c in enumerate(x.unbind(), 1):
        p(c)
        freq += (p.record[0] * (lengths >= j)[:, None, None]).sum(0)
    return variance.cpu(), (freq / lengths.sum()).cpu()


def select(variance, freq, n=3):
    primary = variance.argsort(dim=1, descending=True)[:, :n]
    low = freq.clone()
    low.scatter_(1, primary, float("inf"))
    spare = low.argsort(dim=1)[:, :6 * n]
    retained = variance.gather(1, primary).sum(1) / variance.sum(1)
    return dict(first=primary.tolist(), low=spare.tolist(), variance_fraction=retained.tolist(),
                sacrificed_share=freq.gather(1, spare).sum(1).tolist())


class Shared(CFB):
    def __init__(self, base, dev, router, design, fixed):
        super().__init__(base, dev)
        self.router = router
        selected = torch.tensor(design["first"])
        n = selected.size(1)
        free = torch.tensor(design["low"]) if fixed else torch.arange(64, 64 + 6*n).repeat(4, 1)
        self.width = 64 if fixed else 64 + 6*n
        owner = torch.full((4, self.width), -1)
        source = torch.arange(self.width).repeat(4, 1)
        for slot in range(7):
            position = selected if slot == 0 else free[:, (slot-1)*n:slot*n]
            source.scatter_(1, position, selected)
            owner.scatter_(1, position, slot)
        self.owner = owner.to(dev)[None]
        self.source = source.to(dev)[None]
        self.fixed = fixed

    def initial(self, batch):
        v = super().initial(batch)
        key = v[6].new_zeros(batch, 4 * self.width)
        links = v[6].new_full((batch, 4 * self.width * 24), .5)
        return (*v[:6], links, key, v[8], torch.zeros(batch, dtype=torch.long, device=self.dev),
                torch.zeros(batch, dtype=torch.bool, device=self.dev))

    def message(self, state, indices, ids):
        code = self.router(ids).argmax(-1)
        state[9].index_copy_(0, indices, code)
        return code

    def step(self, x, state, extras=None):
        selected = state[9][:, None, None]
        enabled = (self.owner < 0) | self.owner.eq(selected)
        reset = enabled | state[10][:, None, None]
        logits, updated, tape = super().step(x, state[:9], (enabled, reset))
        return logits, (*updated, state[9], x.eq(0)), tape

    def address(self, key, extras):
        return key.gather(2, self.source.expand(len(key), -1, -1)) * extras[0]

    def read(self, key, prev):
        raw = super().read(key, prev)
        if self.fixed:
            raw = raw + 0.5 * (1 - key.sum(-1, keepdim=True))
        return raw

    def write(self, prev, kp, eta, value, reset, extras):
        # kp already carries the preceding step's role. Only reset is
        # restricted by the active role, never a pending write.
        alpha = kp * eta[:, :, None]
        moved = prev + alpha.unsqueeze(-1) * (value.unsqueeze(2) - prev)
        gate = reset[:, :, None] * extras[1]
        return moved + gate.unsqueeze(-1) * (0.5 - moved)


def decision(result, base, wide):
    grade = judge(result, base)
    grade["close"] = all(result[k]["percent"][field] >= wide[k]["percent"][field] - 3
                         for k, field in [("five", "name"), ("mixed", "known")])
    grade["ok"] = grade["passed"] and grade["close"]
    return grade


@torch.inference_mode()
def experiment(seed, dev):
    w = weights(seed)
    q = CFB(w, dev)
    variance, freq = features(q)
    design = select(variance, freq)
    panels, meta = settings((438703, 628757, 465491))
    info = dict(seed=seed, meta=meta, wiring=design, variance=variance.tolist(), frequency=freq.tolist())
    info["A"] = run_panels(q, panels, baseline=True)
    save(f"results/R3Q/test_{seed}.json", info)
    for arm in "CG":
        controller = load_competition(seed, arm, dev)
        for size in "XFS":
            model = Scoped(w, dev, controller) if size == "X" else Shared(w, dev, controller, design, size == "F")
            row = run_panels(model, panels)
            info[arm + size] = row
            row["grades"] = decision(row, info["A"], info[arm + "X"])
            save(f"results/R3Q/test_{seed}.json", info)
            print("saved", seed, arm, size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--device", default="cuda")
    opt = p.parse_args()
    torch.set_num_threads(1)
    for s in opt.seed:
        experiment(s, opt.device)
