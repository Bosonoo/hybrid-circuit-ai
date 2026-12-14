"""Streaming inference for the pulse models. No dialogue cache, slot labels or transcript input."""
import sys
from pathlib import Path
import math

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lessons import (Q, A, W, L, WORK, BOS, PAD, EOS, words, spell, unspell, print_words, load_json, Codec)
from pulse import State, build, count


def question(c, text):
    seq = words(text)
    if not 1 <= len(seq) <= Q:
        raise ValueError(f"Expected 1 to {Q} input words and punctuation marks")
    x = [[c.inp.get(w.lower(), 1), -1] + spell(w) for w in seq]
    return x + [[0, -1] + [0] * W] * (Q - len(x))


def answer(c, text, length=A):
    seq = words(text) + [EOS]
    if len(seq) > length:
        raise ValueError("Answer too long")
    x = [[c.inp.get(w.lower(), 1) if w != EOS else 3, c.out.get(w, -1)] + spell(w) for w in seq]
    return x + [[0, -1] + [0] * W] * (length - len(x))


def restore(run, phase, c, device, prefix="L1", builder=build):
    path = WORK / f"{prefix}_{run}_{phase}.pt"
    obj = torch.load(path, map_location="cpu", weights_only=True)
    meta = obj["meta"]
    assert meta["arm"] == run[0] and meta["seed"] == int(run[1])
    net = builder(run[0], c, int(run[1]), device)
    assert meta["parameters"] == count(net)
    net.load_state_dict(obj["model"], strict=True)
    return net.eval(), meta


class Stream:
    """Immutable network and interface, with all state passed explicitly."""
    def __init__(self, net, codec):
        self.net = net
        self.c = codec
        self.device = net.pos.device
        self.fixed = net.physical()
        self.feedback = torch.tensor(codec.lex_feedback(), device=self.device)

    def tensor(self, prompts):
        enc = {}
        for q in prompts:
            if q not in enc:
                enc[q] = question(self.c, q)
        return torch.tensor([enc[q] for q in prompts], device=self.device, dtype=torch.int32)[:, None]

    def step(self, prompts, state=None):
        return self.net.hear(self.tensor(prompts), state, self.fixed, save=True)

    def generate(self, turn, limit=24):
        n = turn.spelling.shape[0]
        letters = turn.spelling.argmax(-1).tolist()
        strings = [[unspell(v) for v in row] for row in letters]
        loopback = torch.tensor([[self.c.inp.get(w.lower(), 1) for w in row] for row in strings],
                                device=self.device)
        vocab = len(self.c.lex)
        prev = torch.full((n, 1), 2, device=self.device, dtype=torch.long)
        ended = torch.zeros_like(prev, dtype=torch.bool)
        state = (None, None)
        tokens = []
        for j in range(limit):
            logits, state = self.net.say(turn.context, prev, self.fixed, state)
            ix = logits.argmax(-1)
            ended = ended | (ix == 0)
            tokens.append(ix)
            source = loopback.gather(1, (ix - vocab).clamp_min(0))
            prev = torch.where(ix < vocab, self.feedback[ix.clamp_max(vocab-1)], source)
            if (j+1) % 4 == 0 and ended.all():
                break
        chosen = torch.cat(tokens, 1).tolist()
        replies, finished, use = [], [], []
        for row, spelling in zip(chosen, strings):
            seq = row[:row.index(0)] if 0 in row else row
            replies.append(print_words([self.c.lex[i] if i < vocab else spelling[i-vocab] for i in seq]))
            finished.append(0 in row)
            use.append([i - vocab for i in seq if i >= vocab])
        return replies, dict(finished=finished, read=strings, source=use)

    def live(self, prompts, state=None):
        turn = self.step(prompts, state)
        emitted, aux = self.generate(turn)
        return emitted, turn.state, aux

    def likelihood(self, prompts, gold):
        turn = self.net.hear(self.tensor(prompts), weights=self.fixed)
        x = torch.tensor([answer(self.c, line) for line in gold], dtype=torch.int32, device=self.device)
        ll = self.net.logprob(turn, x, self.fixed)
        return (-(ll * x[..., 0].ne(0)).sum(1) / math.log(2)).tolist()
