"""R3F. Training inputs. The scored panels are defined separately."""
import hashlib
from pathlib import Path
import random
import re
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from question_fit import PEOPLE, TRAIN, ROLES
from long_visit import ABC, prompt
from reference import generator

BATCH, WINDOW, UPDATES = 16, 48, 900

INTRO = (
    "My {}'s name is {}.", "My {} is called {}.", "My {} goes by {}.",
    "I call my {} {}.", "Please remember my {} is {}.", "I named my {} {}.",
    "My {} has the name {}.", "The name of my {} is {}.", "My {} is named {}.",
    "You can call my {} {}.", "For my {}, the name is {}.", "My {} is {}.",
    "Meet my {}, {}.", "Everybody calls my {} {}.", "Here's my {}, {}.",
)
CHANGE = (
    "Actually, my {}'s name is {}.", "No, my {} is called {}.",
    "Correction, my {}'s name is {}.", "Actually I call my {} {}.",
    "My {} is now called {}.", "I changed my {}'s name to {}.",
    "Please call my {} {}.", "The right name for my {} is {}.",
    "I meant my {} is named {}.", "Make my {}'s name {}.", "No, my {} is {}.",
    "My {} goes by a new name, {}.", "Sorry, my {}'s name is {}.",
)


def names(r):
    role = r.choice(ROLES)
    first, last = r.sample(PEOPLE[:24], 2)

    def question():
        return r.choice(TRAIN if r.random() < .8 else TRAIN[:2]).format(role)

    if r.random() < .8:
        yield question(), "I don't know."
    for form, n in ((INTRO, first), (CHANGE, last)):
        term = f"{role}'s name is {n}."
        yield r.choice(form if r.random() < .8 else form[:2]).format(role, n), "Okay, your " + term
        yield question(), "Your " + term
        if r.random() < .45:
            yield question(), "Your " + term


def practice(r, world):
    # One consistent injective renaming of people used in this episode,
    # so the original generator cannot leak our 16 reserved identities.
    rows = [(q, a) for q, a, *_ in world.Session(r, r.randint(6, 12), practice=True).run()]
    rex = re.compile(r"\b(" + "|".join(PEOPLE) + r")\b")
    word = sorted({s for pair in rows for line in pair for s in rex.findall(line)})
    mapping = dict(zip(word, r.sample(PEOPLE[:24], len(word)), strict=True))
    change = lambda line: rex.sub(lambda m: mapping[m[0]], line)
    for q, a in rows:
        yield change(q), change(a)


def pack(seed, updates=UPDATES, dev="cuda"):
    world = generator()
    rng = random.Random(837119 + seed)
    length = updates * WINDOW
    lines = []
    log = dict(name_episodes=0, rehearsal_episodes=0, prompts=0, characters=length*BATCH)
    raw = np.zeros((BATCH, length, 4), np.int64)
    held = re.compile(r"\b(" + "|".join(PEOPLE[24:]) + r")\b")
    for row in raw:
        offset = 0
        while offset < length:
            lesson = rng.random() < .6
            sample = names(rng) if lesson else practice(rng, world)
            log["name_episodes" if lesson else "rehearsal_episodes"] += 1
            for j, (q, a) in enumerate(sample):
                assert not held.search(q+" "+a) and 0 < len(q) <= 80
                x = prompt(q)
                y = [ABC[c] for c in a+"\n"]
                end = min(length, offset + len(x) + len(y))
                output = row[offset:end]
                output[:, 0] = (x+y)[:len(output)]
                # The space just before the reply predicts its first character.
                output[:, 1] = ([-100]*(len(x)-1) + y + [-100])[:len(output)]
                output[:, 2] = len(lines)
                output[0, 3] = int(j == 0)
                lines.append([ABC[c] for c in q] + [0]*(80-len(q)))
                offset = end
                log["prompts"] += 1
                if offset >= length:
                    break
    log["targets"] = int((raw[:, :, 1] >= 0).sum())
    data = raw.reshape(BATCH, updates, WINDOW, 4).transpose(1, 2, 0, 3)
    code, goal, event, reset = np.moveaxis(data, -1, 0)
    start = event[:, :1]
    n = int((event - start).max()) + 1
    log["max_lines"] = n
    # Each learner sees the current question only, repeated across its own
    # ticks. Future questions packed on other batch lanes never interact.
    index = (event - start) + n * np.arange(BATCH)[None, None, :]
    by_row = np.minimum(start[:, 0, :, None] + np.arange(n), event[:, -1, :, None])
    inputs = np.asarray(lines, dtype=np.int64)[by_row].reshape(updates, BATCH*n, 80)
    stamp = hashlib.blake2b(digest_size=16)
    tensors = []
    for arr in (code, goal, reset.astype(bool), index, inputs):
        arr = np.ascontiguousarray(arr)
        stamp.update(arr.tobytes())
        tensors.append(torch.from_numpy(arr).to(dev))
    return list(zip(*tensors, strict=True)), stamp.hexdigest(), log
