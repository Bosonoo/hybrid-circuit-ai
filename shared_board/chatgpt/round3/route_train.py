"""R3R. Learn the voltage choosing a context from a whole incoming line.

The training generator knows groups of lines. The deployed selector takes
only letter IDs. None of its parameters or current encode a name value
to be substituted into a reply. Supervision and limitations in README.
"""
import argparse
import functools
import hashlib
import os
from pathlib import Path
import random
import sys

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "round2"))
from pulse import Charge, Recurrent
from long_visit import PEOPLE, GEOM, SIZES, WAYS, ABC, save
from map_links import ROLES

MAX = 80
WIDTH = dict(C=95, G=55)
HOME = Path(os.environ.get("CIRCUIT_WORK", Path.home() / "Documents/data/chatgpt-v1/round3"))
assert not HOME.resolve().is_relative_to(HERE.parents[2].resolve())


def labeled_message(group, rand):
    """All phrases, role groups and names here are for training only."""
    choice = rand.choice
    if group < 6:
        role = ROLES[group]
        name = choice(PEOPLE[:24])
        if rand.random() < .4:
            return choice([f"What is my {role}'s name?", f"What is my {role} called?"])
        clause = choice([f"my {role}'s name is {name}.", f"my {role} is called {name}."])
        return variant(clause, rand)
    size = choice(list(SIZES))
    shape = choice(list(GEOM))
    way = choice(WAYS)
    if list(GEOM).index(shape) == (2 * list(SIZES).index(size) + WAYS.index(way)) % 8:
        shape = list(GEOM)[(list(GEOM).index(shape) + 1) % 8]
    pic = f"a {size} {shape} going {way}."
    return choice([
        "Good morning.", "Hello.", "Hi.", "Good night.", "Thank you.", "How are you?",
        "What is my favourite food?", "My favourite colour is red.", "Where do I live?", "I live in Dubbo.",
        "The light is off.", "The light is on.", "Is the light on?", "Is the light off?", "I flip the switch.",
        "I have six pens.", "I get two more pens.", "How many pens do I have?", "Where is the ball?",
        "The ball is under the left cup.", "I swap the middle cup and the right cup.",
        "What is my picture?", "Draw my picture.", "I want " + pic, "Draw " + pic, "My picture is " + pic,
        f"Make it {size}.", "Which picture do I want?", "I like red best.",
    ])


def variant(clause, rand):
    intro = rand.choice(["", "", "No, ", "Actually, "])
    return intro + clause if intro else "M" + clause[1:]


def encode(lines, device):
    ids = [[ABC.get(c, 64) for c in s] for s in lines]
    if any(not x or len(x) > MAX or 0 in x for x in ids):
        raise ValueError("Expected single lines of 1 to 80 characters")
    return torch.tensor([x + [0] * (MAX - len(x)) for x in ids], device=device)


class Router(nn.Module):
    def __init__(self, family):
        super().__init__()
        unit = Charge if family == "C" else Recurrent
        self.embed = nn.Embedding(65, 24, padding_idx=0)
        self.control = unit(72, WIDTH[family], fast=True)
        self.drive = nn.Linear(WIDTH[family], 9)

    def forward(self, line):
        # Sliding three-letter taps. No role, word index or speaker label.
        e = self.embed(line).tanh()
        z = torch.zeros_like(e[:, :1])
        taps = torch.cat((e, torch.cat((z, e[:, :-1]), 1),
                          torch.cat((z, z, e[:, :-2]), 1)), 2)
        h, _ = self.control(taps)
        a = self.drive(h)
        score = a[:, :, 8].masked_fill(line == 0, -1e4)
        return (score.softmax(1).unsqueeze(-1) * a[:, :, :8]).sum(1)


def best_match(scores):
    """Training and scoring only. No numbered address targets."""
    rows = scores.detach().cpu().double().tolist()

    @functools.lru_cache(None)
    def solve(i, bits):
        if i == len(rows):
            return 0., ()
        choices = []
        for j in range(8):
            if bits & (1 << j):
                continue
            rest, ids = solve(i + 1, bits | (1 << j))
            choices.append((rows[i][j] + rest, (j,) + ids))
        return max(choices)
    return list(solve(0, 0)[1])


def batches(seed, total=280):
    g = random.Random(28101 + seed)
    for _ in range(total):
        yield [labeled_message(i, g) for i in range(7) for j in range(16)]


def fit(seed, family, device):
    torch.manual_seed(8000 + seed)
    model = Router(family).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.0002)
    digest = hashlib.blake2b(digest_size=16)
    record = []
    for i, lines in enumerate(batches(seed), 1):
        digest.update(("\n".join(lines) + "\n").encode())
        logits = model(encode(lines, device)).reshape(7, 16, 8)
        ids = best_match(logits.mean(1))
        y = torch.tensor(ids, device=device).repeat_interleave(16)
        out = logits.flatten(0, 1)
        loss = nn.functional.cross_entropy(out, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i == 1 or i % 20 == 0:
            record.append(dict(step=i, loss=float(loss.detach()),
                               hits=int((out.argmax(1) == y).sum()), grouping=ids))
    folder = HOME / "R3R"
    folder.mkdir(parents=True, exist_ok=True)
    tag = f"{family}{seed}"
    torch.save(model.cpu().state_dict(), folder / f"{tag}.pt")
    save(f"results/R3R/{tag}_fit.json", dict(seed=seed, family=family, training=digest.hexdigest(),
                                         parameters=sum(p.numel() for p in model.parameters()), curve=record))


def restore(seed, family, dev, folder=HOME / "R3R"):
    m = Router(family)
    m.load_state_dict(torch.load(folder / f"{family}{seed}.pt", map_location="cpu", weights_only=True))
    return m.eval().to(dev)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    torch.set_num_threads(2)
    sizes = [sum(p.numel() for p in Router(f).parameters()) for f in "CG"]
    assert max(sizes) <= 1.01 * min(sizes)
    assert len(PEOPLE) == 40
    for seed in (1, 2, 3):
        for family in "CG":
            fit(seed, family, a.device)
            print("saved", family, seed, flush=True)
