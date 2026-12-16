"""R3N. Unseen histories in irregular order. The arrays supplied as answers
are only available to the loss or analysis. RGB, letters and repetitions are
the only learner inputs.
"""
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gesture_world import World, Panels, ABC, VOCAB, SIDE, encode

SALTS = (675829, 278311)
CONDITIONS = (("two", 2), ("six", 6), ("twelve", 12), ("word", 6), ("before", 6), ("after", 6))
PANEL = 128
HELD = ("i call it {}.", "we name this {}.", "its name is {}.", "you can say {}.")
HELD_CHANGE = ("actually, {}.", "i now mean {}.")


def task_list(r, n, condition, clutter=12):
    """Return a list of events. index is a linguistic role except for
    reverse naming, where it is a physical shape. The teacher can
    indicate a shape before, with or after its word.
    """
    sequence = []
    def teach(i, change):
        kind = "change" if change else "teach"
        entry = (kind, i)
        offset = ("gesture", i)
        if condition == "before":
            sequence.extend((offset, entry))
        elif condition == "after":
            sequence.extend((entry, offset))
        else:
            sequence.append(entry)
    for role in r.permutation(n):
        teach(role, False)
    for i in range(clutter):
        sequence.append(("noise", r.integers(n)))
    stop = len(sequence)
    tasks = [(t, i) for t in ("point", "reverse", "pen") for i in range(n)] + [("unknown", n)]
    sequence += [tasks[i] for i in r.permutation(len(tasks))]
    teach(0, True)
    sequence += [("correct", 0), ("neighbor", 1)]
    return sequence, stop


def words_for(r, task, word, kind):
    if task == "teach":
        options = HELD if kind == "word" else ("this is {}.", "meet {}.")
    elif task == "change":
        options = HELD_CHANGE if kind == "word" else ("no, this is {}.",)
    elif task == "gesture":
        return "look here."
    elif task == "noise":
        options = ("look near {}.", "i saw {}.")
    elif task == "pen":
        options = ("draw {}.",)
    elif task == "reverse":
        return "name this."
    else:
        options = ("where is {}?", "find {}.")
    return options[r.integers(len(options))].format(word)


def rival_set(r, n, target):
    # Target and possible counterfactual always appear together at a
    # choice about roles 0 and 1, with a randomly drawn decoy.
    items = [0, 1] if target in (0, 1) else ([] if target is None else [target])
    for i in r.permutation(n+3):
        if len(items) >= 3:
            break
        if i not in items:
            items.append(i)
    return r.permutation(items)


def create(dev, salt, n, kind, batch=PANEL, held=True, clutter=12, language=words_for):
    resource = World("cpu", 1154, held, clutter, False)
    r = np.random.default_rng([salt, n])
    stories = [task_list(r, n, kind, clutter) for _ in range(batch)]
    length = len(stories[0][0])
    start = stories[0][1]
    labels = np.empty((batch, length, 20), dtype=np.int64)
    layout = np.empty((batch, length, 3), dtype=np.int64)
    no_view = np.zeros((batch, length), dtype=bool)
    mark = np.full((2, batch, length), -1, dtype=np.int64)
    alphabet = resource.names.numpy()
    codes = resource.motifs.numpy()
    patterns = np.stack([codes[r.choice(len(codes), n+3, replace=False)] for _ in stories])
    names = np.stack([alphabet[r.choice(len(alphabet), n+1, replace=False)] for _ in stories])
    goal = {key: np.empty((2, batch, count, width), dtype=np.int64)
            for key, count, width in [("point", n, 1), ("reverse", n, 3), ("pen", n, 6),
                                      ("unknown", 1, 1), ("correct", 1, 1), ("neighbor", 1, 1)]}
    at = {k: np.empty(v.shape[1:3], dtype=np.int64) for k, v in goal.items()}
    stale = np.empty((2, batch), dtype=np.int64)
    split = kind in ("before", "after")
    for j, (events, stop) in enumerate(stories):
        assert stop == start
        for t, (task, i) in enumerate(events):
            labels[j, t] = encode(language(r, task, VOCAB[names[j, i]], kind))
            replacing = task == "correct" or (task in ("change", "gesture") and t >= start)
            if replacing:
                view = r.permutation([0, 1, n])
            elif task in ("noise", "unknown", "pen"):
                view = rival_set(r, n, None)
            else:
                view = rival_set(r, n, i)
            if split and t and np.array_equal(layout[j, t-1], view):
                view = np.roll(view, 1)
            layout[j, t] = view
            no_view[j, t] = task == "pen"
            if task == "noise":
                mark[:, j, t] = r.integers(3)
            if task in at:
                at[task][j, i if goal[task].shape[2] > 1 else 0] = t
            for twin in (0, 1):
                target = n if replacing else (1-i if twin and i < 2 else i)
                def position(obj):
                    return int(view[0] != obj) + int(view[2] == obj)
                if task == "gesture" or (task in ("teach", "change") and not split):
                    mark[twin, j, t] = position(target)
                if task == "reverse":
                    mark[twin, j, t] = position(i)
                    goal[task][twin, j, i] = [ABC.index(c) for c in VOCAB[names[j, target]]]
                elif task == "pen":
                    goal[task][twin, j, i] = patterns[j, target]
                elif task == "point":
                    goal[task][twin, j, i] = position(target)
                elif task == "unknown":
                    goal[task][twin, j] = 3
                elif task in ("correct", "neighbor"):
                    goal[task][twin, j] = position(target)
                    if task == "correct":
                        stale[twin, j] = position(twin)
    device = lambda a: torch.as_tensor(a, device=dev)
    tmp = device(patterns)
    pics = resource.seg.to(dev)[torch.arange(5, device=dev), tmp[..., :-1], tmp[..., 1:]].amax(2)
    edges = resource.border.to(dev)
    dots = pics[torch.arange(batch, device=dev)[:, None, None], device(layout)]
    gen = torch.Generator(device=dev).manual_seed(salt + 7)
    rand = lambda *s: torch.rand(*s, device=dev, generator=gen)
    clean = dots[..., None] * resource.light.to(dev) * (.73 + .25 * rand(batch, length, 3, 1, 1, 1))
    clean += .04 * rand(batch, length, 3, SIDE, SIDE, 1)
    clean.masked_fill_(device(no_view)[..., None, None, None, None], 0)
    mask = device(mark)[..., None].eq(torch.arange(3, device=dev))
    rgb = (clean[None] + mask[..., None, None, None] * edges).clamp_(0, 1)
    rgb = rgb.transpose(3, 4).reshape(2*batch, length, SIDE, 3*SIDE, 3)
    text = device(labels).repeat(2, 1, 1)
    count = torch.full(text.shape[:2], 10., device=dev)
    inputs = Panels(text, rgb, count)
    # At test, the examiner cannot leak a previous binding in any new frame.
    assert torch.equal(rgb[:batch, start:], rgb[batch:, start:])
    assert (goal["point"][0, :, :2] != goal["point"][1, :, :2]).all()
    assert (goal["neighbor"][0] != goal["neighbor"][1]).all()
    assert (goal["reverse"][0, :, :2] == goal["reverse"][1, :, [1, 0]].transpose(1, 0, 2)).all()
    assert (mark[0] != mark[1]).sum() == batch * 2
    key = {k: device(v).repeat(2, 1) for k, v in at.items()}
    truth = {k: device(v).flatten(0, 1) for k, v in goal.items()}
    return inputs, key, truth, device(stale).flatten(), start


def chunk(case, k, width):
    signals, at, goal, stale, start = case
    idx = torch.arange(k, k+width, device=stale.device)
    idx = torch.cat((idx, idx+len(stale)//2))
    sub = lambda table: {k: v.index_select(0, idx) for k, v in table.items()}
    return Panels(*(x.index_select(0, idx) for x in signals)), sub(at), sub(goal), stale[idx], start
