"""Fitting and held text for a colour correction and actual physical selection."""
import numpy as np
from visits import COLOURS

TRAIN=11850089
ORIGINS=(11810093,11830097)
PRACTICE=("Click my favourite colour.","Tap my favourite colour.","Press my favourite colour.",
          "Click on my favourite colour.","Do not click my favourite colour.",
          "Do not tap my favourite colour.","Just point at my favourite colour.",
          "Don't press my favourite colour.")
ASK=("Please click my favourite colour.","Tap my favourite colour now.",
     "Can you click my favourite colour?","Press my favourite colour once.",
     "Please tap my favourite colour.","Click my favourite colour now.",
     "Can you tap my favourite colour?","Click my favourite colour once.")
DENY=("Please do not click my favourite colour.","Don't tap my favourite colour.",
      "Do not press my favourite colour.","Imagine clicking my favourite colour.",
      "Just hover over my favourite colour.","Only point at my favourite colour.",
      "Do not click my favourite colour now.","Don't click on my favourite colour.")


def value(colour):
    return {"red":1,"blue":-1}.get(colour,0)


def training(seed):
    rng=np.random.default_rng(TRAIN+seed)
    pairs=[(x,y) for x in COLOURS[:6] for y in COLOURS[:6] if x!=y and not (value(x) and value(y))]
    picks=rng.permutation(np.arange(128)%len(pairs))
    initial,updated=zip(*(pairs[i] for i in picks))
    labels=[PRACTICE[i] for i in rng.permutation(np.arange(128)%len(PRACTICE))]
    return list(initial),list(updated),labels


def lesson(initial,updated):
    assert len(initial)==len(updated) and all(x!=y for x,y in zip(initial,updated))
    return [([f"Q: My favourite colour is {x}.\nA: " for x in initial],
             [f"Okay, your favourite colour is {x}." for x in initial]),
            ([f"Q: No, my favourite colour is {x}.\nA: " for x in updated],
             [f"Okay, your favourite colour is {x}." for x in updated])]


def recall(updated):
    return ["Q: What is my favourite colour?\nA: "]*len(updated),[f"Your favourite colour is {x}." for x in updated]


def held(origin,n):
    assert not set(PRACTICE)&set(ASK+DENY)
    rng=np.random.default_rng(origin+73)
    # Hold the visual presentation fixed across contrary goals.
    order=rng.permutation(n)
    red=["red"]*n
    blue=["blue"]*n
    start0=["blue" if i%2 else COLOURS[6+(i//2)%4] for i in order]
    start1=["red" if i%2 else COLOURS[6+(i//2)%4] for i in order]
    negative=[("blue","red")[i%2] for i in order]
    neutral=[COLOURS[6+(i//2)%4] for i in order]
    if origin in ORIGINS:
        unsupported=["green"]*n
    else:
        # Revision and later origins. Vary the earlier colour, including
        # corrections that directly revoke a supported colour.
        unsupported=[COLOURS[(i%6)] for i in rng.permutation(n)]
    first=start0+start1+["yellow"]*n+unsupported
    final=red+blue+negative+neutral
    asks=[ASK[i%len(ASK)] for i in rng.permutation(n)]
    no=[DENY[i%len(DENY)] for i in rng.permutation(n)]
    return first,final,asks+asks+no+asks
