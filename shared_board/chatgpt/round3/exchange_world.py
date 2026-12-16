"""R3B. Synthetic speech and a changing three-card display. No model labels."""
import hashlib
import itertools
from pathlib import Path
import re
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from exchange import Packet, TOKENS, WIDTH
from gesture_world import ABC, LANG, SIDE, VOCAB, World, encode, pools

FORMS = {
 "teach": ("this is {}.", "meet {}."),
 "where": ("where is {}?", "find {}."),
 "trade": ("swap {} and {}.", "switch {} with {}.", "trade {} and {}.", "exchange {} and {}.",
           "please swap {} with {}.", "trade the names {} and {}.", "switch {} and {} now.",
           "please exchange {} with {}.", "swap the names of {} and {}."),
 "think": ("imagine swapping {} and {}.", "suppose we switch {} and {}.",
           "pretend to swap {} with {}.", "imagine we trade {} and {}.",
           "what if we exchange {} and {}?", "think about switching {} with {}.",
           "imagine a trade of {} and {}.", "pretend {} and {} switch."),
 "keep": ("keep {} and {}.", "leave {} and {} alone.", "do not swap {} with {}.",
          "do not trade {} and {}.", "look at {} and {}.", "keep the names {} and {}.",
          "leave {} and {} as they are.", "ignore {} and {}."),
 "preview": ("in that case, find {}.", "where would you see {}?", "in your plan, where is {}?",
             "in the preview, find {}.", "predict the place for {}.", "where would i find {}?"),
 "pen": ("draw {}.",),
 "name": ("name this.",),
}
FRESH = {**FORMS,
 "trade": ("swap {} for {} please.", "now trade {} with {}.",
           "exchange the names of {} and {}.", "please switch {} and {}."),
 "think": ("suppose i swap {} and {}.", "imagine a switch of {} with {}.",
           "what if we trade {} with {}?", "pretend we exchange {} and {}."),
 "keep": ("do not switch {} and {}.", "leave both {} and {} alone.",
          "keep {} with {} unchanged.", "do not exchange {} for {}."),
 "preview": ("find the predicted {}.", "in that plan, where is {}?",
             "where would we find {}?", "in that preview, find {}."),
}
TASKS = tuple(FORMS)
assert all(not set(FORMS[k]) & set(FRESH[k]) for k in ("trade","think","keep","preview"))
STEPS, BATCH = 1800, 48
PAIRS = np.asarray(list(itertools.permutations(range(3), 2)), dtype=np.int64)


def render(sentence):
    """The old right-aligned letter window plus raw, padded word spellings."""
    s = sentence.strip().lower()
    labels = re.findall(r"[a-z']+", s)
    if not labels or len(labels)>TOKENS or max(map(len,labels)) > WIDTH:
        raise ValueError("Use up to ten words of at most twelve letters")
    tokens = np.zeros((TOKENS, WIDTH), dtype=np.uint8)
    for j, raw in enumerate(labels):
        tokens[j, :len(raw)] = [ABC.index(c) for c in raw]
    return np.asarray(encode(s[-LANG:]), dtype=np.uint8), tokens


class Book:
    """Pre-encode literal messages, only to save repeated tokenization time."""
    def __init__(self, held, fresh, dev):
        self.forms = FRESH if fresh else FORMS
        self.names = pools("cpu", held)[1].numpy()
        self.size = len(self.names)
        self.dev = dev
        self.lookup = {}
        lines = []
        for label, options in self.forms.items():
            n = options[0].count("{}")
            self.lookup[label] = len(lines), n, len(options)
            for msg in options:
                assert msg.count("{}")==n
                for marks in itertools.product(self.names, repeat=n):
                    lines.append(render(msg.format(*[VOCAB[i] for i in marks])))
        self.tails, self.words = [torch.tensor(np.stack(v), device=dev) for v in zip(*lines)]
        self.fingerprint = hashlib.blake2b(digest_size=16)
        for v in (self.tails, self.words):
            self.fingerprint.update(v.cpu().numpy().tobytes())

    def code(self, task, a, b, r):
        start, n, count = self.lookup[task]
        choice = r.integers(count, size=len(a))
        if n:
            choice = choice*self.size + a
        if n==2:
            choice = choice*self.size + b
        return choice + start


def unique(r, size, b):
    i = r.integers(size, size=b)
    j = r.integers(size-1, size=b)
    j += j>=i
    k = r.integers(size-2, size=b)
    k += k>=np.minimum(i,j)
    k += k>=np.maximum(i,j)
    return np.stack((i,j,k),1)


def generate(r, book, b, length=4):
    """Training panel. Three teachings, one probe and four blocks of
    one command and two probes. Each block tests both current and
    hypothetical worlds. Their order and requested words are random.
    """
    idx = np.arange(b)
    names = unique(r, book.size, b)
    current = np.tile(np.arange(3), (b, 1))
    pending = current.copy()
    lectures, markers, target = [], [], []
    none = np.full(b, -1)
    blank = np.full(b, -100)

    def line(form, a, x=None):
        return book.code(form, names[idx, a], names[idx, a if x is None else x], r)

    def add(text, mark=none, label=blank):
        lectures.append(text)
        markers.append(mark)
        target.append(label)

    for i in range(3):
        add(line("teach", i), current[:, i].copy())
    p = r.integers(3, size=b)
    add(line("where", p), label=p)
    for _ in range(length):
        a, x = PAIRS[r.integers(6, size=b)].T
        proposal = current.copy()
        proposal[idx, a], proposal[idx, x] = current[idx, x], current[idx, a]
        kind = r.choice(3, size=b, p=[.46, .34, .20])
        msg = np.choose(kind, [line(s, a, x) for s in ("trade", "think", "keep")])
        add(msg)
        current = np.where((kind==0)[:,None], proposal, current)
        pending = np.where((kind==2)[:,None], pending, proposal)
        before = r.integers(2, size=b)
        for t in range(2):
            f = before==t
            item = np.where(r.integers(2, size=b), a, x)
            add(np.where(f, line("preview", item), line("where", item)),
                label=np.where(f, pending[idx, item], current[idx, item]))
    return np.stack(lectures, 1), np.stack(markers, 1), np.stack(target, 1)


class Cards:
    def __init__(self, dev, seed, held):
        self.world = World(dev, seed, held, 0, False)
        self.dev = dev
        self.g = self.world.g

    def draw(self, glyphs, marker, blank=None):
        """Render independent layouts. Return the pixels and inverse layout."""
        world, dev = self.world, self.dev
        b, t = marker.shape
        rand = lambda *shape: torch.rand(*shape, generator=self.g, device=dev)
        layout = rand(b,t,3).argsort(2)
        mask = world.seg[world.index, glyphs[..., :-1], glyphs[..., 1:]].amax(2)
        chosen = mask[torch.arange(b,device=dev)[:,None,None],layout]
        x = chosen[...,None] * world.light * (.73 + .25*rand(b,t,3,1,1,1))
        x += .04 * rand(b,t,3,SIDE,SIDE,1)
        edge = (layout == marker[...,None])[:, :, :, None,None,None]
        x = (x + world.border*edge).clamp(0,1)
        if blank is not None:
            x.masked_fill_(blank[:,:,None,None,None,None], 0)
        return x.transpose(2,3).reshape(b,t,SIDE,SIDE*3,3), layout.argsort(2)


def prepare(seed, dev, steps=STEPS):
    words = Book(False, False, dev)
    r = np.random.default_rng(862273 + seed)
    pulses = generate(r, words, steps*BATCH)
    count = len(pools("cpu", False)[0])
    motifs = unique(r, count, steps*BATCH)
    digest = words.fingerprint.copy()
    arrays = []
    for piece in (*pulses, motifs):
        digest.update(piece.tobytes())
        x = torch.from_numpy(piece.reshape(steps, BATCH, -1).copy()).to(dev)
        arrays.append(x)
    cards = Cards(dev, 714913+seed, False)
    return words, cards, list(zip(*arrays, strict=True)), digest.hexdigest()


def batch(words, cards, data):
    msg, markers, expected, symbols = data
    forms = cards.world.motifs[symbols]
    rgb, pos = cards.draw(forms, markers)
    targets = pos.gather(2, expected.clamp_min(0)[...,None]).squeeze(-1)
    y = targets.masked_fill(expected<0,-100)
    return Packet(words.tails[msg], words.words[msg], rgb), y
