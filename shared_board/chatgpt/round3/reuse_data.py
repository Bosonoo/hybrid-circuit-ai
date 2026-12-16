"""R3IR. Additional practice with neutral, correction and cancelled requests.

The incidence of a named colour is derived at training time only. Neither
the lexicon nor the target generator is present in the running controller.
"""
import hashlib
from pathlib import Path
import random
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from intent_practice import (NEUTRAL, STILL, POINT, PRESS, REVISE, STEPS, LENGTH, BATCH,
                             COLOURS, pack, words, material)
from project_words import SET, CHANGE, IF, ASK, GO
from picture_book import NAMES

PAUSE = (
    "Cancel the {v} request.", "Don't press {v}.", "No click on {v}.",
    "Cancel going to {v}.", "Ignore {v}.", "Do not move towards {v}.",
    "We don't need {v}.", "Leave {v} alone.", "Never click {v}.",
    "No more {v}.", "Hold off on {v}.", "Cancel the {v} click.",
    "Please stop on the way to {v}.", "Forget the {v} button.",
    "Don't go to the {v} spot.", "Do not press the {v} button.",
    "Please don't touch the {v} one.", "Forget about reaching {v}.",
    "Stop before the {v} spot.", "Don't move to {v} now.",
    "Hands off {v}.", "Cancel the move to {v}.", "Ignore the {v} spot.",
    "Stop trying to reach {v}.", "No clicking on {v} please.",
    "Stay away from {v}.", "Wait on the {v} request.",
    "Forget the click on {v}.", "Do not select {v}.", "Hold back from {v}."
)
ADJUST = (
    "It is the {v} button instead.", "The {v} button was the one.",
    "I prefer the {v} target now.", "The new choice is {v}.",
    "How about {v} instead?", "We need the {v} target.",
    "{v}.", "That's the {v} one.", "I wanted the {v} spot.",
    "I was after {v}.", "That should read {v}.",
    "I have another idea, {v}.", "What I meant was {v}.",
    "Make my choice {v}.", "Take me to {v} instead.",
    "The right one is {v}.", "Change the spot to {v}.",
    "Go for the {v} one instead.", "I picked the wrong one, {v} please.",
    "Correction, it is the {v} one.", "My target was {v}.",
    "The one I have in mind is {v}.", "I was looking at the {v} one.",
    "I'd like the {v} spot instead.", "The colour I meant is {v}.",
    "Can we use {v} instead?", "I would rather use {v}.",
    "Switch to {v} instead.", "That one should have been {v}.",
    "The one I was thinking about is {v}.", "The new target is {v}.",
    "Just {v} please.", "The next colour is {v}.", "What I want is {v}.",
)
CHANGE_WORDS = ("Sorry, ", "Actually, ", "I made a mistake, ", "No, ", "Wait a moment, ",
                "Oops, ", "Well, ", "Hang on, ", "On reflection, ", "Please, ")


def courses():
    # Only existing B1 practice sentences, never a choice of three shapes.
    shapes = tuple(x for family in NAMES for x in family)
    old = (ASK + GO + tuple(f.format(a=h) for f in SET+CHANGE for h in shapes) +
           tuple(f.format(a=a, b=b) for a,b in zip(shapes,shapes[4:]+shapes[:4]) for f in IF))
    edit = REVISE + ADJUST + tuple(head+line[0].lower()+line[1:] for head in CHANGE_WORDS
                                   for line in ADJUST if len(words(head+line))<=16)
    stop = STILL + PAUSE + tuple(prefix+line[0].lower()+line[1:]
                                  for prefix in ("Just ", "I'd like you to ", "Okay, ")
                                  for line in PAUSE)
    extra = tuple(f"Find the {x} one." for x in ["big","small","nearest","top"])
    return (NEUTRAL+old+extra, stop, POINT, PRESS, edit)


def vocabulary():
    return [[s.format(v=c) for s in group for c in COLOURS] for group in courses()]


def entries():
    strings = list(dict.fromkeys(s for group in vocabulary() for s in group))
    return strings, {s:i for i,s in enumerate(strings)}


def practice(seed, dev, steps=STEPS):
    rnd = random.Random(51389 + seed)
    lex, index = entries()
    tables = courses()
    ids = np.asarray([pack(s) for s in lex], np.uint8)
    # Score whether a word names a colour anywhere in the utterance.
    # Supply no per-word position, action type or previous verb label.
    def hue(s):
        found = set(words(s.lower())) & set(COLOURS)
        assert len(found)<=1
        return 0 if not found else COLOURS.index(found.pop())+1
    evidence = [hue(s) for s in lex]
    data = np.zeros((steps, BATCH, 3, 4), np.int32)
    for history in data.reshape(-1,3,4):
        old = 0
        for t, row in enumerate(history):
            group = rnd.choice([0,0,1,2,2,3,3,4] if t==0 else [0,0,1,1,2,3,4,4,4,4])
            col = rnd.randrange(3)
            table = tables[group]
            if group==0 and rnd.random() < .56:
                table = NEUTRAL
            if group==1 and rnd.random() < .38:
                table = STILL
            if group==4 and rnd.random() < .27:
                table = REVISE
            line = rnd.choice(table).format(v=COLOURS[col])
            k = index[line]
            action = (old if old>=2 else 1) if group==4 else group
            # A new message without a named target puts an unfinished
            # pointer action on hold. Normal listening resumes thereafter.
            if not evidence[k] and old>=2:
                action=1
            row[:] = k, action, col if action>=2 else -100, evidence[k]
            old = action
    (_, _, tape), _ = material(seed, "cpu", steps)
    digest = hashlib.blake2b(digest_size=16)
    for x in (ids, data, tape.numpy()):
        digest.update(x.tobytes())
    return (torch.from_numpy(ids).to(dev), torch.from_numpy(data).to(dev), tape.to(dev)), digest.hexdigest()
