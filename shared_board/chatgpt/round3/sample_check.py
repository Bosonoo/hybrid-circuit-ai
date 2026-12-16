"""Parity of new inference against the 18-line run3 fixture, including seed 2's error."""
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stream_cfb import ABC, ALPHABET, CFB, Player, weights

QUESTIONS = [
    "Hello.", "My dog's name is Rex.", "My picture is a small left square going right.",
    "The ball is under the left cup.", "What is my dog's name?", "Draw my picture.",
    "Make it big.", "I swap the left cup and the right cup.", "Draw my picture.",
    "Make it go up.", "Which way does my picture go?", "Where is the ball?",
    "No, my picture is a tiny zigzag going down.", "What is my picture?",
    "Draw my picture.", "Draw a medium right hook going left.",
    "Draw a small path going up, right, up, left.", "Where do I live?"
]
# Saved greedy outputs in results/circuit_v1/run3/CFB_s{1,2,3}.json, not training targets.
SAVED = [
    "Hello!",
    "Okay, your dog's name is Rex.",
    "Okay, your picture is a small left square going right.",
    "Okay, the ball is under the left cup.",
    "Your dog's name is Rex.",
    "Your picture is a small left square going right: ruld: 666888444222",
    "Okay, your picture is a big left square going right.",
    "Okay.",
    "Your picture is a big left square going right: ruld: 666666888888444444222222",
    "Okay, your picture is a big left square going up.",
    "Your picture goes up.",
    "The ball is under the right cup.",
    "Okay, your picture is a tiny zigzag going down.",
    "Your picture is a tiny zigzag going down.",
    "Your picture is a tiny zigzag going down: drdr: 22662266",
    "lur: 444488886666",
    "urul: 888666888444",
    "I don't know."
]


def play(player, qs=QUESTIONS):
    def step(c):
        return int(player(torch.tensor([c]))[0])
    for q in qs:
        for c in "Q: " + q + "\nA: ":
            idx = step(ABC.get(c, 64))
        reply = ""
        while idx != 0 and len(reply) < 96:
            reply += ALPHABET[idx]
            idx = step(idx)
        step(0)
        yield reply


@torch.inference_mode()
def check(dev):
    found = []
    for s in (1, 2, 3):
        net = CFB(weights(s), dev)
        player = Player(net, 1)
        said = list(play(player))
        expected = SAVED.copy()
        if s == 2:
            expected[4] = "Your dog's name is Alice."
        found.append(dict(seed=s, matched=sum(a == b for a, b in zip(said, expected)),
                          saved=len(expected), replies=said))
    return found


if __name__ == "__main__":
    torch.set_num_threads(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    result = check(dev)
    out = Path("results/R3D_sample.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    assert all(r["matched"] == 18 for r in result)
