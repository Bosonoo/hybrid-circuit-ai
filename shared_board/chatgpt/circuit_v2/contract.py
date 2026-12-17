"""Public numerical contract. Simulated device I/O only."""
from dataclasses import dataclass, asdict
import hashlib
import json
from typing import NamedTuple

import torch

KEYS = tuple("abcdefghijklmnopqrstuvwxyz0123456789") + (
    "Space","Enter","Backspace","Delete","Tab","Esc","Left","Right","Up","Down","Home","End",
    "PgUp","PgDown","Insert","Minus","Equal","BracketL","BracketR","Semi","Quote","Comma","Period",
    "Slash","Backslash","Backtick")
MODS = ("Shift", "Ctrl", "Alt", "Win")
K = len(KEYS)
LINES = K + 4
CAP = 6.


@dataclass(frozen=True)
class Config:
    seed: int = 1
    batch: int = 4
    ticks: int = 64
    lr: float = .0003
    stage: str = "smoke"
    horizon: int = 200
    version: int = 1
    device: str = "cuda"

    def stamp(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


class Observation(NamedTuple):
    pixels: torch.Tensor   # linear RGB, B x 3 x 128 x 128
    cursor: torch.Tensor   # actual position in simulator pixels
    displacement: torch.Tensor
    buttons: torch.Tensor
    keys: torch.Tensor
    elapsed: torch.Tensor  # seconds
    age: torch.Tensor      # seconds since last captured image
    fresh: torch.Tensor    # camera delivered a distinct time sample


class Output(NamedTuple):
    drives: torch.Tensor   # four competing rails, then move
    gaze: torch.Tensor
    pressure: torch.Tensor   # left, right, middle, wheel up and down
    keys: torch.Tensor       # idle plus one per ordinary key
    modifiers: torch.Tensor
    text: torch.Tensor       # legacy rehearsal only


class Body(NamedTuple):
    cursor: torch.Tensor
    displacement: torch.Tensor
    buttons: torch.Tensor
    keys: torch.Tensor
    residual: torch.Tensor


class Command(NamedTuple):
    move: torch.Tensor
    velocity: torch.Tensor
    buttons: torch.Tensor
    keys: torch.Tensor
    wheel: torch.Tensor


def rest(xy):
    z = xy.new_zeros
    return Body(xy, z(xy.shape), z(len(xy), 3), z(len(xy), LINES), z(xy.shape))


def limited(v):
    return v * (CAP / v.norm(dim=-1, keepdim=True).clamp_min(CAP))


def speed(drives):
    x = drives[..., :4]
    return CAP * (x[..., ::2] - x[..., 1::2])


def edge(old, level):
    return torch.where(level >= .65, 1., torch.where(level <= .35, 0., old))


def propose(out, body):
    v = limited(speed(out.drives))
    move = (out.drives[..., 4] >= .5) & (v.square().sum(-1) >= .08**2)
    buttons = edge(body.buttons, out.pressure[..., :3])
    wheel = out.pressure[..., 3] - out.pressure[..., 4]
    wheel = wheel.sign() * (wheel.abs() >= .65)
    # A single physical key at a time. Held levels yield no repeats.
    vkey = out.keys[..., 1:]
    firing = edge(body.keys[..., :K], vkey)
    key = torch.arange(K, device=v.device) == vkey.argmax(-1, keepdim=True)
    ordinary = firing * key
    mods = edge(body.keys[..., K:], out.modifiers)
    return Command(move, v * move[..., None], buttons, torch.cat((ordinary, mods), -1), wheel)


def veto(cmd, permitted):
    # Can only suppress. Clearing held levels causes explicit releases.
    gate = permitted[..., None]
    return Command(cmd.move & permitted, cmd.velocity * gate, cmd.buttons * gate,
                   cmd.keys * gate, cmd.wheel * permitted)


def apply(body, cmd, integer=False, perturb=None):
    v = cmd.velocity
    if perturb is not None:
        v = limited(v + perturb * cmd.move[..., None])
    intended = (v + body.residual) * cmd.move[..., None]
    delta = intended.round() if integer else intended
    dest = (body.cursor + delta).clamp(1., 126.)
    return Body(dest, dest-body.cursor, cmd.buttons, cmd.keys, intended-delta)


def detach(x, copy=False):
    if isinstance(x, torch.Tensor):
        return x.detach().clone() if copy else x.detach()
    if isinstance(x, tuple):
        return type(x)(*(detach(t, copy) for t in x))
    return x
