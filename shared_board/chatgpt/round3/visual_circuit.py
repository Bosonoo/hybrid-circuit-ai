"""One trained visual circuit, plus a small RGB display and its input controls.

The display knows only the current pixels and layout. It never binds a word
to a card. A saved brain contains just neural tensors and a model identifier.
"""
from pathlib import Path
import random
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from row_capacity import model
from gesture_world import World, Panels, VOCAB, encode, words
from gesture_train import HOME, checksum
from adjacent import Live

TAG = "CPE1"


class Display:
    def __init__(self, seed):
        self.world = World("cpu", seed, True, 0, False)
        self.options = tuple(VOCAB[i] for i in self.world.names)
        self.gen = torch.Generator().manual_seed(seed)
        self.random = random.Random(seed)
        self.hand = []
        self.refill()

    def refill(self):
        self.hand = self.random.sample(range(len(self.world.motifs)), 3)

    def replace(self, index):
        token = self.random.randrange(len(self.world.motifs))
        while token in self.hand:
            token = self.random.randrange(len(self.world.motifs))
        self.hand[index] = token

    def shuffle(self):
        old = self.hand[:]
        while self.hand == old:
            self.random.shuffle(self.hand)

    def layout(self, marker=None):
        heights = self.world.motifs[self.hand]
        mask = self.world.seg[self.world.index, heights[:, :-1], heights[:, 1:]].amax(1)
        level = .73 + .25 * torch.rand(3, 1, 1, 1, generator=self.gen)
        rgb = mask[..., None] * self.world.light * level
        rgb += .04 * torch.rand(3, 15, 15, 1, generator=self.gen)
        if marker is not None:
            rgb[marker] = (rgb[marker]+self.world.border).clamp(0, 1)
        return rgb.transpose(0, 1).reshape(15, 45, 3)


class Brain:
    @torch.inference_mode()
    def __init__(self, tag=TAG, network=None):
        self.tag = tag
        self.network = network if network is not None else model(tag, "cpu", "D")
        self.identity = checksum(self.network)
        self.clear()

    @torch.inference_mode()
    def clear(self):
        self.state = self.network.initial(1)

    @torch.inference_mode()
    def step(self, line, rgb):
        """No extra inputs about what the prompt means or what should happen."""
        data = Panels(torch.tensor([[encode(line)]]), rgb.reshape(1, 1, 15, 45, 3),
                      torch.tensor([[10.0]]))
        out, self.state = self.network(data, self.state)
        p, w, d = [a[0, 0].argmax(-1) for a in out]
        return int(p), words(w.tolist()), tuple(d.tolist())

    def dump(self, f):
        torch.save({"network": self.identity, "live": tuple(v.detach().clone() for v in self.state)}, f)

    @torch.inference_mode()
    def restore(self, f):
        doc = torch.load(f, map_location="cpu", weights_only=True)
        if set(doc) != {"network", "live"} or doc["network"] != self.identity:
            raise ValueError("This state belongs to a different model.")
        values = doc["live"]
        if len(values) != len(self.state):
            raise ValueError("Invalid number of state fields.")
        for v, ref in zip(values, self.state):
            if type(v) is not torch.Tensor or v.dtype != ref.dtype or v.shape != ref.shape:
                raise ValueError("Invalid state field.")
            if not torch.isfinite(v).all() or v.abs().max() > 1.0001:
                raise ValueError("Invalid state range.")
        self.state = Live(*values)


def action(brain, display, key, word, pos):
    """The buttons produce only user words and visible images.

    Always compute all three outputs. The user determines which to read.
    """
    choices = dict(teach=("this is "+word+".", pos), change=("no, this is "+word+".", pos),
                   gesture=("look here.", pos), utter=("this is "+word+".", None),
                   find=("where is "+word+"?", None), reverse=("name this.", pos),
                   draw=("draw "+word+".", None), distract=("i saw "+word+".", pos))
    text, marked = choices[key]
    data = display.layout(marked) if key != "draw" else torch.zeros(15, 45, 3)
    return text, data, brain.step(text, data)


def snapshot_files(name, tag):
    folder = HOME / "sessions" / name
    folder.mkdir(parents=True, exist_ok=True)
    if folder.resolve().is_relative_to(HERE.parents[2]):
        raise ValueError("Use a private directory outside Git.")
    return folder / (tag+".pt"), folder / (tag+".part")


def save_private(brain, name, tag):
    target, temp = snapshot_files(name, tag)
    if target.is_symlink() or temp.is_symlink():
        raise ValueError("Please use a regular file.")
    brain.dump(temp)
    temp.replace(target)


def photo(raw, pixels):
    # A discrete enlargement of the actual 15x15 intensity samples.
    a = (raw.clamp(0, 1).numpy()*255).round().astype(np.uint8)
    enlarged = np.repeat(np.repeat(a, pixels, axis=0), pixels, axis=1)
    h, w, _ = enlarged.shape
    return f"P6\n{w} {h}\n255\n".encode()+enlarged.tobytes()
