"""Unseen wording for the second R3I panel. No training imports this file."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from intent_practice import examples, pack
from scenes import COLOURS
from interrupt_world import CANCEL, CHANGE, N, build

STOP = (
    "Stop moving the cursor.", "Please don't do anything else.",
    "Cancel what I just asked.", "Wait there and don't move.",
    "Hold your position please.", "On second thought, don't click.",
    "Just stay still now.", "Please pause the movement.",
)
EDIT = (
    "No, it was the {v} one.", "Sorry, go for {v} instead.",
    "Actually the target should be {v}.", "Let's make that {v}.",
    "Wait, I was thinking of {v}.", "No, change the colour to {v}.",
    "Whoops, I mean {v}.", "Sorry, the spot I want is {v}.",
)


def validate():
    # Compare the actual normalized letter inputs, including punctuation
    # encoded as all-zero tokens, with the practice tensors.
    key = lambda x: repr(pack(x.lower()))
    practice = {key(s) for s in examples()}
    previous = {key(q.format(v=c)) for q in CANCEL+CHANGE for c in COLOURS}
    new = {key(q.format(v=c)) for q in STOP+EDIT for c in COLOURS}
    assert not (practice & (previous | new))
    assert len(previous) == len(new) == 32 and not previous & new
    return dict(distinct_practice=len(practice), former=len(previous), fresh=len(new))


def panel(seed, fresh):
    validate()
    source = build(seed if not fresh else 910717+seed)
    if not fresh:
        return source
    scene, a, b, prompts, stamp = source
    r = np.random.default_rng(779234+seed)
    for task, forms in (("W", STOP), ("I", EDIT)):
        seq = r.permutation(np.arange(N) % len(forms))
        prompts[task] = [forms[j].format(v=COLOURS[k]) for j, k in zip(seq, b[:N], strict=True)] * 2
    tag = hashlib.blake2b(stamp.encode()+json.dumps(prompts, sort_keys=True).encode(), digest_size=16).hexdigest()
    return scene, a, b, prompts, tag


if __name__ == "__main__":
    print(validate())
    for seed in (1, 2, 3):
        assert panel(seed, True)[-1] == panel(seed, True)[-1]
