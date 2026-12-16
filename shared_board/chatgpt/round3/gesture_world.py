"""R3G. Paired synthetic worlds. Only RGB, text and sample count reach the model."""
from collections import namedtuple
import hashlib
import string

import torch

SIDE = 15
LEVELS = 6
PREFIX = ["da", "wu", "me", "ki", "so", "la", "fo", "nu"]
SUFFIX = list("xbtgfkzp")
VOCAB = [p + c for p in PREFIX for c in SUFFIX]
ABC = "_" + string.ascii_lowercase + " .?,'"
assert len(ABC) == 32
TEMPLATES = ("this is {}.", "meet {}.", "look near {}.", "i saw {}.", "find {}.",
             "where is {}?", "name this.", "draw {}.", "no, this is {}.")
LANG = 20
Panels = namedtuple("Panels", "text rgb reps")
Goal = namedtuple("Goal", "point reverse pen stale")
Schedule = namedtuple("Schedule", "point reverse pen")


def order(d):
    return Schedule([d+j for j in [2, 3, 4, 10, 11]], [d+j for j in [5, 6, 12, 13]],
                    [d+j for j in [7, 8, 14, 15]])


def encode(text):
    if len(text) > LANG:
        raise ValueError(text)
    return [ABC.index(c) for c in text.rjust(LANG)]


def words(letters):
    return "".join(ABC[c] for c in letters).lstrip()


def segments(dev):
    """Antialiased line segments on a regular display. y increases downwards."""
    x0 = torch.arange(5, device=dev)[:, None, None, None, None] * 2. + 2.
    y0 = torch.arange(6, device=dev)[None, :, None, None, None] * 2. + 2.
    dy = torch.arange(6, device=dev)[None, None, :, None, None] * 2. + 2. - y0
    grid = torch.arange(SIDE, device=dev)
    y, x = torch.meshgrid(grid.float(), grid.float(), indexing="ij")
    dx, dv = x - x0, y - y0
    projection = ((2 * dx + dv * dy) / (4 + dy.square())).clamp(0, 1)
    dist = ((dx - 2 * projection).square() + (dv - dy * projection).square()).sqrt()
    return (1.05 - dist).clamp(0, 1)


def pools(dev, held):
    nums = torch.arange(6**6, device=dev)
    values = (nums[:, None] // (6 ** torch.arange(6, device=dev))) % 6
    excluded = (values * torch.tensor([1, 2, 3, 4, 3, 2], device=dev)).sum(1) % 5 == 0
    terms = torch.arange(64, device=dev)
    unseen = (terms // 8 + terms % 8) % 4 == 0
    return values[excluded == held], terms[unseen == held]


def triples(randint, b, total):
    """Three distinct uniform draws without a rejection loop."""
    x = randint(total, (b,))
    j = randint(total-1, (b,))
    y = j + (j >= x)
    k = randint(total-2, (b,))
    z = k + (k >= torch.minimum(x, y))
    z += z >= torch.maximum(x, y)
    return torch.stack((x, y, z), 1)


class World:
    def __init__(self, dev, seed, held, clutter, paired, rate=None):
        self.g = torch.Generator(device=dev).manual_seed(seed)
        self.dev, self.d, self.paired, self.rate = dev, clutter, paired, rate
        self.motifs, self.names = pools(dev, held)
        self.seg = segments(dev)
        self.letter = torch.tensor([[encode(s.format(n)) for n in VOCAB] for s in TEMPLATES], device=dev)
        self.spelling = torch.tensor([[ABC.index(c) for c in n] for n in VOCAB], device=dev)
        grid = torch.arange(SIDE, device=dev)
        edge = (grid == 0) | (grid == SIDE-1)
        self.border = ((edge[:, None] | edge[None, :]).float()[:, :, None]
                       * torch.tensor([.96, .54, .03], device=dev))
        self.light = torch.tensor([.30, .72, .94], device=dev)
        self.index = torch.arange(5, device=dev)
        self.schedule = order(clutter)

    def batch(self, b, intervention="none"):
        """B independent worlds, doubled only in the paired test.

        The order in the doubled batch is all original histories followed by
        all counterfactual histories. Interventions do not change the RNG.
        """
        d, dev = self.d, self.dev
        t = d + 16
        rand = lambda *s: torch.rand(*s, generator=self.g, device=dev)
        ri = lambda n, s: torch.randint(n, s, generator=self.g, device=dev)
        names = self.names[triples(ri, b, len(self.names))]
        heights = self.motifs[triples(ri, b, len(self.motifs))]
        masks = self.seg[self.index, heights[..., :-1], heights[..., 1:]].amax(2)
        layout = rand(b, t, 3).argsort(2)
        shape = masks[torch.arange(b, device=dev)[:, None, None], layout]
        clean = shape[..., None] * self.light * (.73 + .25 * rand(b, t, 3, 1, 1, 1))
        clean = clean + .04 * rand(b, t, 3, SIDE, SIDE, 1)
        clean[:, self.schedule.pen] = 0
        repeat = 2 ** ri(3, (b, t))
        if self.rate is not None:
            repeat.fill_(self.rate)
        # Fixed episode order, varied wording and roles. Correct one already
        # named object. Distractor gestures have no reliable relation to words.
        view = ri(2, (b, t))
        view[:, 2:2+d] += 2
        view[:, self.schedule.point] += 4
        view[:, self.schedule.reverse] = 6
        view[:, self.schedule.pen] = 7
        view[:, d+9] = 8
        which = ri(2, (b, t))
        which[:, 0] = 0
        which[:, 1] = 1
        which[:, self.schedule.point] = torch.tensor([0, 1, 2, 0, 1], device=dev)
        which[:, self.schedule.pen] = torch.tensor([0, 1, 0, 1], device=dev)
        which[:, d+9] = 0
        msg = self.letter[view, names.gather(1, which)]
        distract = ri(3, (b, d))
        swap = ri(2, (b,)) if not self.paired else torch.zeros(b, device=dev, dtype=torch.long)
        if self.paired:
            names, heights, layout, clean, msg, repeat, distract = [
                torch.cat((z, z), 0) for z in (names, heights, layout, clean, msg, repeat, distract)]
            swap = torch.cat((swap, 1 - swap), 0)
        total = len(swap)
        a, y = swap, 1 - swap
        z = torch.full_like(a, 2)
        zero, one = torch.zeros_like(a), torch.ones_like(a)
        indicated = torch.full((total, t), -1, device=dev, dtype=torch.long)
        indicated[:, :2] = torch.stack((a, y), 1)
        indicated[:, 2:2+d] = distract
        indicated[:, self.schedule.reverse] = torch.stack((zero, one, z, y), 1)
        indicated[:, d+9] = z
        cue = layout.eq(indicated[:, :, None])
        if intervention in ("no_border", "no_pixels"):
            cue[:, :2] = False
            if intervention == "no_pixels":
                clean[:, :2] = 0
        elif intervention == "shuffle":
            for start in range(0, total, b):
                # Exchange the visible border positions with the preceding world.
                cue[start:start+b, :2] = cue[start:start+b, :2].roll(1, 0)
        elif intervention != "none":
            raise ValueError(intervention)
        rgb = (clean + self.border * cue[..., None, None, None]).clamp(0, 1)
        rgb = rgb.transpose(2, 3).reshape(total, t, SIDE, 3*SIDE, 3)
        pos = layout[:, self.schedule.point].argsort(2)
        target = torch.stack((a, y, zero, z, y), 1)
        pick = pos.gather(2, target.unsqueeze(-1)).squeeze(-1)
        pick[:, 2] = 3
        stale = pos[:, 3].gather(1, a[:, None]).squeeze(1)
        reverse = self.spelling[names.gather(1, torch.stack((a, y, zero, one), 1))]
        pen = heights[torch.arange(total, device=dev)[:, None], torch.stack((a, y, z, y), 1)]
        return Panels(msg, rgb, repeat.float()), Goal(pick, reverse, pen, stale)


def fingerprint(pack):
    digest = hashlib.blake2b(digest_size=16)
    for x in pack:
        digest.update(x.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()
