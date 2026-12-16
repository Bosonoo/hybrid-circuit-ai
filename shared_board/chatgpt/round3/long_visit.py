"""New closed conversations for v1.1. All references remain in the scorer."""
import hashlib
import json
from pathlib import Path
import random
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stream_cfb import ABC, ALPHABET, CFB, Player, weights

PEOPLE = ("Rex Max Bella Lucy Daisy Milo Rosie Oscar Ruby Teddy Molly Coco Jack Lily Toby Sam Ben Mia Leo Emma Noah Ava "
          "Zoe Amy Anna Alice Ivy Hugo Evie Nora Ada Ellie Lola Fred Penny Gus Pearl Ned Ted Dora").split()
SIDES = ["left", "middle", "right"]
N = "no one two three four five six seven eight nine ten".split()
SIZES = {"tiny": 2, "small": 3, "medium": 4, "big": 6}
GEOM = {"line": "r", "left corner": "ru", "right corner": "rd", "left hook": "rul",
        "right hook": "rdl", "left square": "ruld", "right square": "rdlu", "zigzag": "ruru"}
WAYS = ["right", "up", "left", "down"]


def picture(s, w):
    name, span = list(SIZES.items())[s]
    shape, turns = list(GEOM.items())[(2 * s + w) % 8]
    letters = "ruld"
    heads = [(letters.index(c) + w) % 4 for c in turns]
    code = "".join(letters[i] for i in heads) + ": " + "".join("6842"[i] * span for i in heads)
    return f"a {name} {shape} going {WAYS[w]}", code


def session(r, i, people=PEOPLE):
    """A shuffled held picture, similar keys, unobserved fact and state changes."""
    rows, last = [], {}
    roles = r.sample("dog cat sister brother friend teacher".split(), 6)
    names = r.sample(people, 7)
    s, w = divmod(i % 16, 4)
    pic, path = picture(s, w)
    light = r.choice(["on", "off"])
    side = r.choice(SIDES)
    num = r.randint(2, 7)

    def add(q, a, kind, key=None, write=False):
        gap = len(rows) - last[key] if key in last else 0
        if write:
            last[key] = len(rows)
        rows.append((q, a, kind, gap if not write else 0))

    def tell(j, update=False):
        role = roles[j]
        if update:
            names[j] = names[5 + j]
        desc = f"your {role}'s name is {names[j]}."
        q = f"my {role}'s name is {names[j]}." if r.getrandbits(1) else f"my {role} is called {names[j]}."
        add(("Actually, " + q) if update else "M" + q[1:], "Okay, " + desc,
            "correct" if update else "tell", role, True)

    def ask(j):
        role = roles[j]
        q = r.choice([f"What is my {role}'s name?", f"What is my {role} called?"])
        if role in last:
            add(q, f"Your {role}'s name is {names[j]}.", "name", role)
        else:
            add(q, "I don't know.", "unknown")

    def draw():
        add("Draw my picture.", f"Your picture is {pic}: {path}", "draw", "pic")

    def count():
        add("How many pens do I have?", f"You have {N[num]} pens.", "count", "pens")

    def swap():
        nonlocal side
        x, y = r.sample(SIDES, 2)
        side = y if side == x else x if side == y else side
        add(f"I swap the {x} cup and the {y} cup.", "Okay.", "swap", "cup", True)

    def ball():
        add("Where is the ball?", f"The ball is under the {side} cup.", "cup", "cup")

    def switch():
        nonlocal light
        light = "off" if light == "on" else "on"
        add("I flip the switch.", "Okay.", "switch", "light", True)

    def lamp():
        choice = r.choice(["on", "off"])
        opinion = "Yes" if choice == light else "No"
        add(f"Is the light {choice}?", f"{opinion}, the light is {light}.", "lamp", "light")

    add("Hello.", "Hello!", "fill")
    tell(0)
    tell(1)
    orig_size = (s + 1) % 4
    orig = "a " + list(SIZES)[orig_size] + " " + pic.split(" ", 2)[2]
    add("My picture is " + orig + ".", f"Okay, your picture is {orig}.", "picture", "pic", True)
    add(f"The light is {light}.", f"Okay, the light is {light}.", "light", "light", True)
    add(f"The ball is under the {side} cup.", f"Okay, the ball is under the {side} cup.", "place", "cup", True)
    add(f"I have {N[num]} pens.", f"Okay, you have {N[num]} pens.", "amount", "pens", True)
    ask(5)
    ask(0)
    tell(2)
    add(f"Make it {list(SIZES)[s]}.", f"Okay, your picture is {pic}.", "edit", "pic", True)
    draw()
    tell(0, True)
    ask(1)
    switch()
    swap()
    num += 2
    add("I get two more pens.", "Okay.", "add", "pens", True)
    ask(0)
    tell(3)
    ask(4)
    count()
    lamp()
    ball()
    ask(2)
    ask(1)
    tell(1, True)
    tell(4)
    draw()
    ask(3)
    swap()
    ask(0)
    switch()
    add("Thank you.", "You are welcome.", "fill")
    count()
    ask(5)
    add("Where do I live?", "I don't know.", "unknown")
    count()
    ask(2)
    ask(3)
    ask(4)
    ask(1)
    ask(0)
    lamp()
    ball()
    draw()
    ask(5)
    add("What is my picture?", f"Your picture is {pic}.", "description", "pic")
    add("Good night.", "Good night!", "fill")
    assert len(rows) == 48
    return rows


def make_panel(seed=381921, size=64, people=PEOPLE):
    rng = random.Random(seed)
    index = list(range(size))
    rng.shuffle(index)
    return [session(rng, i, people) for i in index]


def prompt(q):
    return [ABC[c] for c in "Q: " + q + "\nA: "]


def digest(panel, guesses, caps, examples=3):
    counts, errors = defaultdict(lambda: [0, 0]), defaultdict(list)
    for i, rows in enumerate(panel):
        earlier = False
        for j, (q, a, tag, gap) in enumerate(rows):
            said = guesses[i][j]
            ok = said == a and not caps[i][j]
            labels = ["all", tag, "after_error" if earlier else "until_error"]
            if gap:
                labels.append("known")
                if gap >= 11:
                    labels.extend(["late", "late_" + tag])
                else:
                    labels.append("early")
            for key in labels:
                counts[key][0] += int(ok)
                counts[key][1] += 1
            if not ok and len(errors[tag]) < examples:
                errors[tag].append([i, j, q, a, said])
            earlier |= not ok
    return dict(counts=dict(counts), percent={k: round(100 * v[0] / v[1], 3) for k, v in counts.items()},
                forced_break=sum(sum(row) for row in caps), errors=dict(errors))


def visit(player, panel, teach=False, hook=None, boundaries=(), collect=None):
    """Parallel, asynchronous turns. Each row gets just its prompt then the chosen
    continuation, without timing hints, padding between questions or state resets.
    """
    b = len(panel)
    assert b == player.b
    player.reset()
    # R3LR includes idle positions if an internal waveform needs a longer
    # envelope. The ordinary interface below remains unpadded.
    shape = getattr(hook, "prompt", prompt)
    qs = [[([0] if j in boundaries else []) + shape(r[0]) for j, r in enumerate(row)] for row in panel]
    reply = ["" for _ in panel]
    guesses = [[] for _ in panel]
    caps = [[] for _ in panel]
    sent = np.zeros(b, dtype=np.int64)
    x = torch.from_numpy(sent)
    positions = [-len(row[0]) for row in qs]
    left = b
    step = 0
    while left:
        for i, row in enumerate(qs):
            j = len(guesses[i])
            pos = positions[i]
            if j < len(row) and -len(row[j]) <= pos < 0:
                sent[i] = row[j][pos]
        if hook:
            hook(player, positions, guesses, step)
        output = player(x).cpu().tolist()
        step += 1
        for i, pred in enumerate(output):
            j = len(guesses[i])
            if j >= len(qs[i]):
                continue
            pos = positions[i] + 1
            if pos >= 0:
                target = panel[i][j][1] if teach else None
                if teach:
                    # Save a mismatch on early or late newline even when the
                    # visible characters happen to match the desired text.
                    stop = pos == len(target)
                    sent[i] = 0 if stop else ABC[target[pos]]
                    if not stop or pred != 0:
                        reply[i] += ALPHABET[pred]
                else:
                    stop = pred == 0 or pos == 96
                    sent[i] = 0 if stop else pred
                    if not stop:
                        reply[i] += ALPHABET[pred]
                if stop:
                    guesses[i].append(reply[i])
                    caps[i].append(bool(not teach and pred != 0))
                    reply[i] = ""
                    j += 1
                    if j < len(qs[i]):
                        # First process the answer's newline, then the new prompt.
                        pos = -len(qs[i][j]) - 1
                    else:
                        left -= 1
            positions[i] = pos
    if collect is not None:
        collect(guesses, caps)
    return dict(beats=step, **digest(panel, guesses, caps),
                outcomes=["".join("1" if p == r[1] and not c else "0"
                                  for p, r, c in zip(g, rows, cap))
                          for g, rows, cap in zip(guesses, panel, caps)])


def save(path, data):
    dst = Path(path)
    dst.parent.mkdir(exist_ok=True, parents=True)
    dst.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert all(x["matched"] == 18 for x in json.loads(Path("results/R3D_sample.json").read_text()))
    panel = make_panel()
    identity = hashlib.blake2b(json.dumps(panel).encode(), digest_size=16).hexdigest()
    for seed in (1, 2, 3):
        p = Player(CFB(weights(seed), dev), len(panel))
        out = dict(seed=seed, panel=identity, teacher=visit(p, panel, True), free=visit(p, panel))
        save(f"results/R3D_{seed}.json", out)
        print("saved seed", seed, flush=True)


if __name__ == "__main__":
    main()
