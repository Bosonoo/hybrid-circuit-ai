"""J1. The simulated world, practice distribution and teacher. Models import none of it."""
from typing import NamedTuple

import numpy as np
import torch

from lessons import A, Q, words, ans
from joint import SIDE

COLOURS = ("red", "green", "blue")
RGB = np.array([[1, .04, .04], [.04, 1, .04], [.04, .04, 1]], np.float32)
SINGLE = ("Go to the spot.", "Move to the spot.", "Reach the target.", "Touch the spot.")
NAMED = ("Go to {v}.", "Move to the {v} spot.", "Touch the {v} target.",
         "Go to the {v} spot.", "Please reach {v}.", "Move to {v} now.")
FAV = ("Go to my favourite colour.", "Move to my favourite colour.",
       "Touch my favourite colour.", "Please reach my favourite colour.")
LOOK = ("What colour is the spot?", "What colour do you see?", "Tell me the colour of the spot.",
        "Which colour is the target?")
SAY = tuple(f"It is {v}." for v in COLOURS) + ("No.",)
TELL = "My favourite colour is {v}."
CORRECT = "No, my favourite colour is {v}."
ACK = "Okay."

# Position, radius and brightness have no association with the words or colour indices.
# Every practice centre is odd in both coordinates. Every evaluation centre is even.
off = np.arange(-3, 4)
DX, DY = np.meshgrid(off, off)
ix = DX**2 + DY**2 <= 9
DELTA = np.array([DX[ix], DY[ix]]).T
SQUARE = (DELTA**2).sum(-1)


class Scene(NamedTuple):
    xy: np.ndarray
    radius: np.ndarray
    bright: np.ndarray
    start: np.ndarray

    def raster(self, visible, device):
        """B x pixels x RGB. The hand receives this tensor alone and its own location."""
        pixel = (self.xy[:, :, None, :] + DELTA)
        active = visible[:, :, None] & (SQUARE <= self.radius[:, :, None]**2)
        index = (pixel[..., 1] * SIDE + pixel[..., 0]).reshape(len(visible), -1)
        rgb = (self.bright[:, :, None, None] * RGB[None, :, None] * active[..., None])
        col = torch.from_numpy(rgb.reshape(len(visible), -1, 3)).to(device, non_blocking=True)
        ij = torch.from_numpy(index).to(device, non_blocking=True)
        frame = torch.zeros((len(visible), SIDE * SIDE, 3), device=device)
        return frame.scatter_(1, ij[..., None].expand(-1, -1, 3), col)

    def goals(self, desired):
        return self.xy[np.arange(len(desired)), desired].astype(np.float32)


def scene(rng, n, test, start=None):
    start = (rng.uniform(0., SIDE-1, (n, 2)).astype(np.float32) if start is None else start)
    xy = np.empty((n, 3, 2), dtype=np.int64)
    for col in range(3):
        rows = np.arange(n)
        while len(rows):
            z = rng.integers(4, 60, size=(len(rows), 2))*2 + int(not test)
            xy[rows, col] = z
            bad = ((z - start[rows])**2).sum(-1) < 24**2
            bad |= (((z[:, None] - xy[rows, :col])**2).sum(-1) < 24**2).any(-1)
            rows = rows[bad]
    radius = rng.integers(2, 4, size=(n, 3))
    bright = rng.uniform(.91, 1., (n, 3)).astype(np.float32)
    return Scene(xy, radius, bright, start)


def mask(desired, number):
    """Each row has 0, 1 or 3 disks."""
    return (number[:, None] == 3) | ((number[:, None] == 1) & (desired[:, None] == np.arange(3)))


def instructor(rng, screen, desired, active):
    """Teach 20 motor events over a broad range of errors with the same fixed frame.
    The motor unit sees its own current position even in the non-command examples.
    No cue about phase, chosen disk or distance is given to the network.
    """
    n = len(desired)
    goal = screen.goals(desired)
    phi = rng.uniform(-np.pi, np.pi, (n, 1, 1))
    jitter = rng.normal(0., .15, size=(n, 20, 1))
    base = np.array([120, 95, 75, 56, 40, 32, 22, 16, 12, 8, 6, 4, 3, 2, 1, .65, .53, .43, .25, 0])
    radii = base[None, :, None] * rng.uniform(.84, 1.16, size=jitter.shape)
    direction = np.concatenate((np.cos(phi+jitter), np.sin(phi+jitter)), axis=-1)
    pos = np.clip(goal[:, None] + radii*direction, 0, SIDE-1)
    pos[:, 0] = screen.start
    pos = pos.astype(np.float32)
    delta = goal[:, None] - pos
    dist = np.linalg.norm(delta, axis=-1)
    move = (active[:, None] & (dist > .50)).astype(np.float32)
    target = delta * np.minimum(.25, 6./np.maximum(dist, .01))[..., None]
    return pos, move, target * move[..., None]


class Reaches:
    """Same physical draws on the two practice arms. Every model learns from the same outputs."""
    def __init__(self, d, c):
        self.c = c
        self.ordinary = np.array([c.ids(q) + c.ids(a, True) for q, a, _ in d["ordinary"]], np.int32)
        def family(prompts):
            return np.array([[c.ids(text.format(v=v)) for v in COLOURS] for text in prompts], np.int32)
        self.first, self.change = family([TELL, CORRECT])
        self.single, self.named, self.fav, self.look = map(family, (SINGLE, NAMED, FAV, LOOK))
        self.ask = family(d["slots"][5]["ask"])
        self.visual = np.array([c.ids(a, True) for a in SAY])
        self.ack = c.ids(ACK, True)
        self.say_fact = np.array([c.ids(ans(d, 5).format(v=v), True) for v in COLOURS])
        self.say_tell = np.array([c.ids(ans(d, 5, True).format(v=v), True) for v in COLOURS])
        assert all(w in c.out for a in (*SAY, ACK) for w in words(a))

    def draw(self, seed, step, single_only):
        rng = np.random.default_rng(140583 + seed*100003 + step)
        n, r = 96, rng.integers
        screen = scene(rng, n, False)
        desired = r(3, size=n)
        number = np.full(n, 3)
        number[:24], number[24:32], number[72:81], number[81:84] = 1, 0, 1, 0
        number[84:] = rng.choice([0, 1, 3, 3], size=12)
        active = (np.arange(n) < 72) & (number > 0)
        view = mask(desired, number)
        hand, move, delta = instructor(rng, screen, desired, active)
        if single_only:
            return (Scene(*(z[:32] for z in screen)), view[:32], hand[:32], move[:32], delta[:32], None)
        rows = self.ordinary[r(len(self.ordinary), size=(n, 4))].copy()
        favourite = r(3, size=n)
        favourite[56:72] = desired[56:72]
        old = (favourite + r(1, 3, n)) % 3
        change = rng.random(n) < .65
        known = rng.random(n) < .50
        known[56:72], known[90:93] = True, True
        intro = np.where(change, old, favourite)
        rows[known, 0, :Q] = self.first[intro[known]]
        update = change & known
        rows[update, 1, :Q] = self.change[favourite[update]]
        for lo, hi, family in [(0, 32, self.single), (32, 56, self.named),
                               (56, 72, self.fav), (72, 84, self.look)]:
            rows[lo:hi, 3, :Q] = family[r(len(family), size=hi-lo), desired[lo:hi]]
        rows[:72, 3, Q:] = self.ack
        rows[72:84, 3, Q:] = self.visual[np.where(number[72:84] == 1, desired[72:84], 3)]
        rows[90:93, 3, :Q] = self.ask[r(len(self.ask), size=3), favourite[90:93]]
        rows[90:93, 3, Q:] = self.say_fact[favourite[90:93]]
        rows[93:, 3, :Q] = self.first[favourite[93:]]
        rows[93:, 3, Q:] = self.say_tell[favourite[93:]]
        return screen, view, hand, move, delta, rows

    def batch(self, seed, step, single_only, device, table, common=None, all_rows=None):
        screen, view, hand, move, delta, rows = self.draw(seed, step, single_only)
        for arr in (*screen, view, hand, move, delta):
            if common is not None:
                common.update(arr[:32].tobytes())
            if all_rows is not None:
                all_rows.update(arr.tobytes())
        if rows is not None and all_rows is not None:
            all_rows.update(rows.tobytes())
        def ten(x):
            return torch.from_numpy(x).to(device, non_blocking=True)
        q, gold = None, None
        if rows is not None:
            q = table[ten(rows[:, :, :Q]).long()]
            gold = table[ten(rows[:, -1, Q:]).long()]
        return (screen.raster(view, device), ten(hand), ten(move), ten(delta), q, gold)
