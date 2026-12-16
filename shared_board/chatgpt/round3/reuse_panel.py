"""R3IR. Reserved requests include new cancellations mentioning a colour."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from reuse_data import entries, words, pack
from intent_panel import STOP, EDIT, panel, validate, COLOURS
from interrupt_world import CANCEL, CHANGE, N, build
from steady_test import FRESH

WITH_TARGET = (
    "Don't click the {v} spot after all.",
    "Cancel that request for {v}.", "Stop going towards {v}.",
    "Forget what I said about {v}.", "Don't press the {v} one now.",
    "Please stop before you get to {v}.", "Leave the {v} one alone please.",
    "Do not go near the {v} button.",
)
RETARGET = (
    "Oops, I really meant {v}.", "I was trying to say {v}.",
    "Actually I wanted the {v} button.", "Let's change the target to {v}.",
    "That should be the {v} spot.", "My mistake, I meant to say {v}.",
    "Would you use {v} instead please?", "No, my choice is the {v} one.",
)


def inspect():
    def key(x):
        return tuple(w for w in words(x.lower()) if w[0].isalpha())
    def identity(x):
        return repr(pack(x.lower()))
    counts = validate()
    for f in (key, identity):
        practice = {f(s) for s in entries()[0]}
        seen = set()
        for group in (CANCEL+CHANGE, STOP+EDIT, WITH_TARGET+RETARGET, FRESH):
            x = {f(q.format(v=c)) for q in group for c in COLOURS}
            assert not (x & practice or x & seen), x & (practice|seen)
            seen.update(x)
        counts.update(training=len(practice), reserved=len(seen))
        if f is key:
            counts["lexical"] = len(practice)
    return counts


def new(seed):
    screen, a, b, lines, stamp = build(673213+seed)
    r = np.random.default_rng([673213, seed])
    for k, choices, target in [("W",WITH_TARGET,a), ("I",RETARGET,b)]:
        deck = r.permutation(np.arange(N)%len(choices))
        lines[k] = [choices[j].format(v=COLOURS[i]) for j,i in zip(deck,target[:N],strict=True)]*2
    digest = hashlib.blake2b(stamp.encode()+json.dumps(lines,sort_keys=True).encode(),digest_size=16)
    return screen,a,b,lines,digest.hexdigest()


if __name__=="__main__":
    print(inspect())
    for s in [1,2,3]:
        assert new(s)[-1]==new(s)[-1]
