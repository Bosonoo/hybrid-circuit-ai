"""R3U. Assign credit to a user word through the survival of charge.

There are no assigned contexts or ground-truth addresses in the loss.
The task is to return one word. Each mention has a fixed training-only
value channel for its last word. No such channel exists in deployment.
"""
import argparse
import hashlib
from pathlib import Path
import random
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from route_train import Router, encode, HOME, save, ROLES
from long_visit import PEOPLE, GEOM, WAYS, SIZES


class WordRouter(Router):
    def forward(self, line):
        return super().forward(line)[:, :7]


def unrelated(r):
    name = r.choice(PEOPLE[:24])
    room = r.choice("garden bedroom hall kitchen yard park shed school shop attic cellar bathroom".split())
    side, other = r.sample(["left", "middle", "right"], 2)
    food = r.choice(["pizza", "soup", "toast", "carrots", "peas", "pancakes", "muffins"])
    size = r.choice(list(SIZES))
    shape = r.choice(list(GEOM))
    way = r.choice(WAYS)
    if (2 * list(SIZES).index(size) + WAYS.index(way)) % 8 == list(GEOM).index(shape):
        shape = list(GEOM)[(list(GEOM).index(shape) + 3) % 8]
    pic = f"a {size} {shape} going {way}."
    num = r.choice("two three four five six seven".split())
    item = r.choice("apples books coins marbles pens shells stamps cards".split())
    return r.choice([
        "Hello.", "Hi.", "Good night.", "Good morning.", "Thank you.", "How are you?",
        f"{name} is in the {room}.", f"{name} goes to the {room}.", f"{name} walks to the {room}.",
        f"Where is {name}?", f"Where is {name}?", "Where do I live?", "Where is my home?",
        f"My favourite food is {food}.", "My favourite colour is green.", "Which colour do I like best?",
        "I live in Broome.", "I like green best.", "What is my favourite food?", "I love sushi.",
        "The light is on.", "The light is off.", "I flip the switch.", "I press the switch.",
        "Is the light on?", "Is the light off?", "Which cup is the ball under?", "Where is the ball?",
        f"The ball is under the {side} cup.", f"I swap the {side} cup and the {other} cup.",
        f"I switch the {side} cup and the {other} cup.", f"I have {num} {item}.",
        f"I get two more {item}.", f"How many {item} do I have?", f"I lose two {item}.",
        "I want " + pic, "My picture is " + pic, "Draw " + pic, "Please draw " + pic,
        "Draw my picture.", "What is my picture?", f"Make it {size}.", f"Make my picture go {way}.",
        "Which picture do I want?", "Draw a small path going left, up, left."
    ])


def example(r):
    names = r.sample(PEOPLE[:24], 8)
    roles = r.sample(ROLES, len(ROLES))
    edits = r.sample(range(6), 2)
    given = []
    for i in range(8):
        j = i if i < 6 else edits[i - 6]
        role = roles[j]
        v = names[i]
        c = r.choice([f"my {role}'s name is {v}.", f"my {role} is called {v}."])
        given.append(("M" + c[1:]) if i < 6 else r.choice(["Actually, ", "No, "]) + c)
    for i, j in enumerate(edits):
        names[j] = names[6 + i]
    for _ in range(6):
        given.insert(r.randrange(len(given) + 1), unrelated(r))
    order = r.sample(range(6), 6)
    asks = [r.choice([f"What is my {roles[i]}'s name?", f"What is my {roles[i]} called?"]) for i in order]
    return given, asks, [names[i] for i in order]


def batch(r, count, dev):
    lines, masks = [], []
    for _ in range(count):
        given, qs, desired = example(r)
        lines += given + qs
        tails = [s.rstrip(".?").split()[-1] for s in given]
        masks.append([[x == word for x in tails] for word in desired])
    # The only target is whether the word emitted equals the desired
    # one, including every occurrence if several messages end in it.
    ids = encode(lines, dev)
    return ids, torch.tensor(masks, device=dev, dtype=torch.float32), lines


def survival(inputs, queries):
    """Result shape B, query, time. Direct mass as in R3P, normalized per address."""
    retained = (1 - inputs).flip(1).cumprod(1).flip(1)
    through = torch.cat((retained[:, 1:], torch.ones_like(retained[:, :1])), 1)
    mass = (inputs * through).transpose(1, 2)
    return queries @ mass


def fit(seed, family, dev):
    torch.manual_seed(9000 + seed)
    rnd = random.Random(175001 + seed)
    model = WordRouter(family).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.0002)
    stamp = hashlib.blake2b(digest_size=16)
    curve = []
    for step in range(1, 701):
        ids, match, lines = batch(rnd, 8, dev)
        stamp.update(("\n".join(lines) + "\n").encode())
        codes = model(ids).reshape(8, 20, 7).softmax(-1)
        prob = survival(codes[:, :14], codes[:, 14:])
        loss = -((prob * match).sum(-1) + 1.e-12).log().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        opt.step()
        if step == 1 or step % 25 == 0:
            hit = match.gather(-1, prob.argmax(-1, keepdim=True)).sum()
            curve.append(dict(step=step, loss=float(loss.detach()), matched=int(hit),
                              mean_peak=float(codes.detach().amax(-1).mean())))
    folder = HOME / "R3U"
    folder.mkdir(exist_ok=True, parents=True)
    torch.save(model.cpu().state_dict(), folder / f"{family}{seed}.pt")
    save(f"results/R3U/{family}{seed}_fit.json", dict(seed=seed, family=family, curve=curve,
         parameters=sum(p.numel() for p in model.parameters()), training=stamp.hexdigest()))


def load_word(seed, family, dev):
    net = WordRouter(family)
    net.load_state_dict(torch.load(HOME / "R3U" / f"{family}{seed}.pt", weights_only=True, map_location="cpu"))
    return net.to(dev).eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, nargs="+", default=[1, 2, 3])
    opt = parser.parse_args()
    torch.set_num_threads(2)
    for seed in opt.seed:
        for family in "CG":
            fit(seed, family, opt.device)
            print("saved", family, seed, flush=True)
