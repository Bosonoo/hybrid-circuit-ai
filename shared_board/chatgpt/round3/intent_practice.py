"""R3I training. Simulated words, posture and pressure targets only."""
import hashlib
from pathlib import Path
import random
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from intent_unit import R2
from lessons import Q, W, spell, words
from contact_book import PRESS, POINT, HOLD
from scenes import COLOURS, FAV

BATCH, LENGTH, STEPS = 64, 84, 1200
STILL = (
    "Stop.", "Stop now.", "Stop moving.", "Hold still.", "Don't move now.",
    "Stay right there.", "Do nothing.", "Stay where you are.", "Please stop.",
    "Wait for me.", "Keep still.", "Wait.", "Leave it.", "Cancel.",
    "Do not continue.", "Don't do it.", "Please cancel.", "Never mind.",
    "Hold on.", "Freeze.", "I changed my mind.", "No more.", "Pause please.",
    "Could you stop moving?", "Wait there please.", "Cancel that click.",
    "Don't click.", "Don't move the pointer.", "Just wait here.",
    "Stop right now.", "Forget about it.", "No, hold on.", "Stop the mouse.",
    "Keep the pointer still.", "No, stop.", "No.", "Don't click {v} now.",
    "Don't touch {v}.", "Forget that.", "Stop the click.", "Stop the motion.",
) + tuple(s for s in HOLD if s in ("Please wait.", "Wait here.", "Don't move.",
                                   "Stay still.", "Do not move.", "Do not click {v}.",
                                   "Don't click {v}.", "Leave the {v} spot alone."))
REVISE = (
    "Actually {v}.", "No, {v}.", "Change it to {v}.", "It should be {v}.",
    "Sorry, I meant {v}.", "Sorry, make it {v}.", "I meant {v}.",
    "I meant the {v} button.", "Try {v} instead.", "Make it {v} instead.",
    "I want {v} instead.", "Sorry, use {v}.", "No, the {v} one.",
    "No, the {v} spot.", "Switch that to {v}.", "Use the {v} one.",
    "I mean {v}.", "Make that {v}.", "Wait, use {v} instead.",
    "Sorry, the {v} one.", "Choose {v} instead.", "Sorry, that was {v}.",
    "Actually, the {v} one.", "Use {v} instead.", "No, it is {v}.",
    "Just the {v} one.", "Change my target to {v}.", "No, target {v}.",
    "Wait, {v} please.", "No, make that {v}.",
)
NEUTRAL = (
    "My dog is called June.", "What is my dog called?", "My favourite colour is {v}.",
    "No, my favourite colour is {v}.", "What is my favourite colour?", "I like {v} best.",
    "I am called Sam.", "What colour is the spot?", "I like the colour {v}.",
    "Where is my dog?", "Yes.", "Hello.", "Goodbye.", "Thank you.", "Okay.",
    "My picture is small.", "Do you know my name?", "My cat likes {v}.",
    "Make it large.", "What did I ask you to draw?", "Draw it.", "Draw my picture.",
    "Show me my picture.", "Draw a house.", "Draw a circle.", "Draw the {v} square.",
    "Put a line above the square.", "What is on the right?", "What is my picture?",
    "First a circle and then a triangle.", "The dog is called Max.", "Let's draw a square.",
    "Make the square bigger.", "Can you remember that?", "I have three pens.",
    "How are you?", "What did I say?", "No, my dog is called Penny.", "What is my name?",
) + tuple(FAV) + tuple(s for s in HOLD if s not in STILL)
TABLES = [NEUTRAL, STILL, POINT, PRESS, REVISE]


def pack(s):
    marks = [spell(w) for w in words(s)]
    assert 0 < len(marks) <= Q
    return marks + [[0]*W]*(Q-len(marks))


def examples():
    return [s.format(v=c) for group in TABLES for s in group for c in COLOURS]


def material(seed, dev, steps=STEPS):
    """Sample from outcomes, never pass an instruction label to the circuit."""
    r = random.Random(82317 + seed)
    lex = list(dict.fromkeys(examples()))
    codes = {q: i for i, q in enumerate(lex)}
    ids = np.asarray([pack(s) for s in lex], np.uint8)
    data = np.zeros((steps, BATCH, 3, 3), np.int32)
    for interaction in data.reshape(-1, 3, 3):
        old = 0
        for i, turn in enumerate(interaction):
            kind = r.choice([0, 0, 1, 1, 2, 2, 3, 3] if i == 0 else [0, 0, 1, 1, 2, 3, 4, 4, 4])
            col = r.randrange(3)
            text = r.choice(TABLES[kind]).format(v=COLOURS[col])
            outcome = (old if old >= 2 else 1) if kind == 4 else kind
            turn[:] = (codes[text], outcome, col if outcome >= 2 else -100)
            old = outcome
    # Target appears after a variable wait, and the taught approach
    # includes subjects starting close, far away or seeing nothing.
    rng = np.random.default_rng(733799+seed)
    def a(low, high):
        return rng.uniform(low, high, (steps, BATCH, 1)).astype(np.float32)
    start = a(0, 131)
    start = np.where(a(0, 1) < .14, a(0, 3), start)
    end = a(.01, .86)
    onset = np.where(a(0, 1)<.13, LENGTH, np.floor(a(0, 51)))
    t = np.arange(LENGTH, dtype=np.float32)
    dt = np.maximum(0, t-onset)
    rate = a(3.1, 6.2)
    approach = np.maximum(start-rate*dt, start*(a(.39, .78)**dt))
    distance = np.maximum(end, approach) + rng.uniform(0,.06,approach.shape).astype(np.float32)
    mass = np.where(t>=onset, a(.91, 1.), a(.01, .2))
    distance = np.where(t>=onset, distance, a(0, 120))
    valid = (distance < 1.12) & (t >= onset)
    near = np.cumsum(valid, axis=-1)
    contact = valid & (near>=2) & (near<=5)
    physical = np.stack([distance, mass, contact], -1).astype(np.float32)
    digest = hashlib.blake2b(digest_size=16)
    for item in (ids, data, physical):
        digest.update(item.tobytes())
    return (torch.from_numpy(ids).to(dev), torch.from_numpy(data).to(dev),
            torch.from_numpy(physical).to(dev)), digest.hexdigest()
