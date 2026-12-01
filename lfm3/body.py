"""The body sense (HANDOFF build step 4a): body readings enter LFM3 as tokens on the reserved spare ids.

A small encoder turns a body snapshot (each line's measured level and its resting level) into K token embeddings;
a forward hook on LFM3's embedding table puts them where the prompt holds reserved ids. Nothing of LFM3 changes:
with no reserved ids in the input the hook does nothing (the identity check covers it).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from attach import BODY_IDS, language_model

MARKER = "[[BODY]]"
DUTY_STEP, RATE_STEP = 0.034, 0.113           # one command step of line 1 duty / line 2 log-rate (hil/draw.py)
D_FEAT = 32


def body_features(duty, rate, rest_duty, rest_rate):
    """32 numbers for one snapshot: raw levels, steps from rest, and their Fourier codes."""
    s1 = (duty - rest_duty) / DUTY_STEP
    s2 = math.log(rate / rest_rate) / RATE_STEP
    raw = [duty, rest_duty, math.log(rate), math.log(rest_rate), s1 / 4, s2 / 6]
    four = []
    for x in (s1 / 4, s2 / 6, (duty - 0.38) / 0.15, (math.log(rate) - math.log(10)) / 0.6):
        for k in (1, 2, 3):
            four += [math.sin(math.pi * k * x), math.cos(math.pi * k * x)]
    return np.array(raw + four + [0.0, 0.0], dtype=np.float32)


def steps_from_rest(duty, rate, rest_duty, rest_rate):
    return (duty - rest_duty) / DUTY_STEP, math.log(rate / rest_rate) / RATE_STEP


class BodyEncoder(nn.Module):
    def __init__(self, d_feat=D_FEAT, d_model=2048, k_tokens=2, d_hidden=512):
        super().__init__()
        self.k, self.d = k_tokens, d_model
        self.net = nn.Sequential(nn.Linear(d_feat, d_hidden), nn.GELU(), nn.Linear(d_hidden, k_tokens * d_model))
        nn.init.normal_(self.net[2].weight, std=0.01)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, f):                       # [n, d_feat] -> [n * k, d_model]
        return self.net(f).view(-1, self.d)


class BodyDoor:
    """Forward hook on the embedding table: reserved ids get the embeddings set with put() (in order)."""

    def __init__(self, model):
        self.embeds = None
        self.seen = 0
        self.handle = language_model(model).embed_tokens.register_forward_hook(self._hook)

    def put(self, embeds):
        self.embeds = embeds

    def _hook(self, module, args, output):
        ids = args[0]
        mask = (ids >= BODY_IDS[0]) & (ids <= BODY_IDS[-1])
        n = int(mask.sum())
        if n == 0:
            return None
        if self.embeds is None or self.embeds.shape[0] != n:
            raise ValueError(f"{n} body tokens in the input but {0 if self.embeds is None else self.embeds.shape[0]} "
                             "embeddings were put")
        self.seen += n
        out = output.clone()
        out[mask] = self.embeds.to(out.dtype)
        return out

    def remove(self):
        self.handle.remove()


def encode(processor, conversation, n_body: int, add_generation_prompt=True, answer: str | None = None):
    """Token ids for a conversation whose text holds MARKER once; the marker becomes n_body reserved ids.

    With answer: the assistant reply is appended and the answer's token positions are returned too.
    """
    tok = processor.tokenizer
    text = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=add_generation_prompt)
    if MARKER in text:
        a, b = text.split(MARKER, 1)
        ids = tok.encode(a, add_special_tokens=False) + BODY_IDS[:n_body] + tok.encode(b, add_special_tokens=False)
    else:
        ids = tok.encode(text, add_special_tokens=False)
    if answer is None:
        return ids
    ans = tok.encode(answer + "<|im_end|>", add_special_tokens=False)
    return ids + ans, (len(ids), len(ids) + len(ans))
