"""Text as a stream of characters, for the language experiment (lang/README.md)."""
from __future__ import annotations

import collections

import numpy as np


class Vocab:
    """The most common characters of the training text, plus one slot for every other character."""

    def __init__(self, chars):
        self.chars = list(chars)
        self.size = len(self.chars) + 1
        self.other = self.size - 1

    @classmethod
    def build(cls, text, size=64):
        return cls([c for c, _ in collections.Counter(text).most_common(size - 1)])

    def encode(self, text):
        table = np.full(0x110000, self.other, dtype=np.int64)
        for i, c in enumerate(self.chars):
            table[ord(c)] = i
        return table[np.frombuffer(text.encode("utf-32-le", errors="replace"), dtype="<u4")]

    def decode(self, ids):
        return "".join(self.chars[i] if i < len(self.chars) else "?" for i in ids)


def load_text(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read().replace("\r\n", "\n")


def split_text(text, held_out=0.05):
    """The last 5% of the file is held out and never trained on."""
    cut = int(len(text) * (1.0 - held_out))
    return text[:cut], text[cut:]


def n_batches(n_ids, B, L):
    return ((n_ids - 1) // B) // L


def stream_batches(ids, B, L):
    """Yield (x, y), each (B, L): B readers go through the text in order from B evenly spaced
    starts, L characters at a time. y is x one character later (the character to predict)."""
    per = (len(ids) - 1) // B
    n = per // L
    x = np.stack([ids[b * per: b * per + n * L] for b in range(B)])
    y = np.stack([ids[b * per + 1: b * per + n * L + 1] for b in range(B)])
    for c in range(n):
        yield x[:, c * L:(c + 1) * L], y[:, c * L:(c + 1) * L]


def floor_bits(train, test, V, alpha=0.1):
    """Bits per character on `test` for letter counts and letter-pair counts taken from `train`."""
    uni = np.bincount(train, minlength=V) + alpha
    pair = np.bincount(train[:-1] * V + train[1:], minlength=V * V).reshape(V, V) + alpha
    pair = pair / pair.sum(axis=1, keepdims=True)
    return dict(letters=float(-np.log2((uni / uni.sum())[test]).mean()),
                letter_pairs=float(-np.log2(pair[test[:-1], test[1:]]).mean()))
