"""R3NR. Adjacent evidence can complete a write in either order."""
from collections import namedtuple
from pathlib import Path
import sys

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gesture_model import Gesture, H
from gesture_world import Panels

Drive = namedtuple("Drive", "text mean objects key value")
Live = namedtuple("Live", "links eligible_word eligible_visual key spelling image")
SALTS = (287813, 524383)
ARMS = ("CPE", "GPE")


class Adjacent(Gesture):
    def __init__(self, arm, paired=True):
        super().__init__(arm)
        assert arm in ARMS
        self.paired = paired
        self.requires_grad_(False)
        self.letters.requires_grad_(True)
        self.control.requires_grad_(True)
        self.field = nn.Linear(3, H)
        self.relevant = nn.Linear(self.control[1].in_features, H)
        # Tied random initialization across O and T for a given visual model.

    def initial(self, b):
        links = super().initial(b)
        z = links.new_zeros
        if not self.paired:
            return Live(links, *(z(b, 0) for _ in range(5)))
        return Live(links, z(b, H), z(b, H), z(b, H, 64), z(b, H, 7), z(b, H, 16))

    @torch.no_grad()
    def signals(self, inputs):
        text, rgb, repeat = inputs
        # E models process each held event once whatever the sampling rate.
        # Cache only fixed receptor responses during training.
        objects, key, _, value = super().sense(text, rgb)
        return Drive(text, rgb.mean((2, 3)), objects, key, value)

    def eligibility(self, signals):
        letters = self.letters(signals.text).tanh().flatten(2)
        response = self.control[0](letters)
        speech = (2 * self.control[1](response)).sigmoid()
        field = self.field(20 * (signals.mean - .1))
        light = (2 * (self.relevant(response) + field)).sigmoid()
        return speech, light

    def update(self, prev, key, v, speech, light):
        now = speech * light
        if not self.paired:
            alpha = key * now[:, :, None]
            links = torch.lerp(prev.links, v.unsqueeze(2), alpha.unsqueeze(-1))
            return prev._replace(links=links)
        # Three mutually exclusive paths per head. A cue can be in flight
        # for just one event. The two residual factors discourage reuse.
        later = speech * (1-light) * prev.eligible_visual
        earlier = light * (1-speech) * prev.eligible_word
        name_next = speech * (1-light) * (1-prev.eligible_visual)
        image_next = light * (1-speech) * (1-prev.eligible_word)
        image, word, load = v.split((16, 7, 1), -1)
        blend = now[..., None]*v + later[..., None]*torch.cat((prev.image, word, load), -1)
        before = earlier[..., None]*torch.cat((image, prev.spelling, load), -1)
        hold = key * (now+later)[..., None] + prev.key * earlier[..., None]
        links = prev.links * (1-hold[..., None])
        links = links + key[..., None] * blend.unsqueeze(-2)
        links = links + prev.key[..., None] * before.unsqueeze(-2)
        return Live(links, name_next, image_next, key, word, image)

    def process(self, features, start=None, at=-1, intervention="none"):
        _, _, objects, keys, values = features
        speech, light = self.eligibility(features)
        state = self.initial(len(keys)) if start is None else start
        series = []
        for t, snap in enumerate(zip(*(a.unbind(1) for a in (keys, values, speech, light)))):
            if t == at:
                if intervention == "clear":
                    state = self.initial(len(keys))
                elif intervention == "cross":
                    state = Live(*(v.roll(len(keys)//2, 0) for v in state))
                else:
                    raise ValueError(intervention)
            series.append(state.links)
            state = self.update(state, *snap)
        result = self.read(objects, keys, values, torch.stack(series, 1))
        return result, state

    def forward(self, inputs, start=None, at=-1, intervention="none"):
        return self.process(self.signals(inputs), start, at, intervention)
