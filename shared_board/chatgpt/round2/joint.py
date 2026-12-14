"""J1. One model, one state, message and motor clocks. No GUI or operating-system input."""
import math
import sys
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lessons import WORK
from pulse import Charge, Recurrent, RETURN, D
from consolidate import SlowPulse
from speak import restore, Stream, answer

SIDE = 128
MH, ZH = dict(C=105, G=45), dict(C=117, G=122)


class Body(NamedTuple):
    voltage: torch.Tensor
    matrix: torch.Tensor
    intention: torch.Tensor
    motion: torch.Tensor


class Sight(NamedTuple):
    point: torch.Tensor
    appearance: torch.Tensor
    request: torch.Tensor


def clip_speed(delta):
    return delta / (torch.linalg.vector_norm(delta, dim=-1, keepdim=True) / 6.).clamp_min(1.)


class Hand(nn.Module):
    """The physical instructor is not here. Only sensed pixels, proprioception and internal drive."""
    def __init__(self, arm, single=False):
        super().__init__()
        self.arm = arm
        m = MH[arm]
        self.width = m
        if single:
            # With no language, only a tonic drive is available.
            self.tonic = nn.Parameter(torch.tensor([0., 0., 0., .65]))
        self.cells = (Charge if arm == "C" else Recurrent)(32, m, fast=True)
        self.movement = nn.Linear(m, 3)
        grid = torch.arange(SIDE, dtype=torch.float32)
        y, x = torch.meshgrid(grid, grid, indexing="ij")
        self.register_buffer("grid", torch.stack((x, y), -1).reshape(-1, 2))
        self.register_buffer("gains", torch.tensor([.375, .75, 1.5, 3., 6., 12., 32., 80.]))
        self.null = nn.Parameter(torch.tensor(12.))

    def sense(self, rgb, drive):
        """Learned spectral competition with known positions of retinal receptors.
        A raw frame is B x 16384 x RGB. A blank frame has a closed form.
        """
        b = drive.shape[0]
        if rgb is None:
            mid = drive.new_full((b, 2), (SIDE-1)/2)
            zero = drive.new_zeros(b, 3)
            mass = (torch.log(drive.new_tensor(float(SIDE * SIDE))) - self.null).sigmoid().expand(b, 1)
            return Sight(mid, torch.cat((zero, mass), -1), drive[:, 3:].tanh())
        sensitivity = 13.5 + 11. * (.25 * drive[:, :3]).tanh()
        scores = (rgb @ sensitivity[:, :, None]).squeeze(-1)
        mass = (scores.logsumexp(-1, keepdim=True) - self.null).sigmoid()
        probability = scores.softmax(-1)
        point = probability @ self.grid
        colour = (probability[:, None] @ rgb).squeeze(1)
        return Sight(point, torch.cat((colour, mass), -1), drive[:, 3:].tanh())

    def step(self, sight, hand, v=None, weights=None):
        # Hand-centred positional receptors compress large displacements.
        delta = sight.point[:, None] - hand
        r = (delta[..., None] / self.gains).tanh().flatten(-2)
        rest = torch.cat(((2*sight.appearance[:, 3:]-1).expand(-1, 8),
                          sight.request.expand(-1, 8)), -1)
        gates = torch.cat((r, rest[:, None].expand(-1, r.shape[1], -1)), -1)
        z, v = self.cells(gates, v, weights)
        y = self.movement(z)
        return y[..., 0], 6. * y[..., 1:].tanh(), v

    def forward(self, rgb, hand):
        eye = self.sense(rgb, self.tonic[None].expand(len(rgb), -1))
        return self.step(eye, hand)


class Joint(SlowPulse):
    """Integrated state. The controller's key, voltage and memory are shared.
    No separately invoked answering network. The hand sees a drive derived
    from those signals and shared word wires. Vision feeds the same voice.
    """
    def __init__(self, arm, c, seed, initial=True):
        torch.manual_seed(seed + 45322)
        super().__init__(arm, c)
        if initial:
            base, _ = restore(arm + str(seed), "mixed", c, "cpu", prefix="L1R")
            missing = self.load_state_dict(base.state_dict(), strict=False)
            assert missing.missing_keys == ["slow"] and not missing.unexpected_keys
        self.requires_grad_(False)
        torch.manual_seed(seed + 69061)
        self.hand = Hand(arm)
        z = ZH[arm]
        context = self.widths[1] + RETURN
        self.command = (Charge if arm == "C" else Recurrent)(context + 2 * D, z, feedback=True, fast=True)
        self.to_hand = nn.Linear(z, 4)
        nn.init.normal_(self.to_hand.weight, std=.005)
        nn.init.zeros_(self.to_hand.bias)
        self.to_voice = nn.Linear(z + 32, context + 1)
        with torch.no_grad():
            self.to_voice.bias[-1] = -1.8

    def start(self, n):
        s = super().start(n)
        return Body(*s, self.pos.new_zeros(n, self.command.width), self.pos.new_zeros(n, self.hand.width))

    def plan(self, q, turn, previous=None, weights=None):
        # The only word shortcut is an unweighted sum of the SAME lexical
        # inputs used in speech. No one extracts a name or a colour.
        ids = q[..., 0].long()
        x = self.wires(ids).tanh()
        avg = x.sum(-2) / ids.ne(0).sum(-1, keepdim=True).clamp_min(1).sqrt()
        avg = avg.tanh()
        h = turn.context.reshape(q.shape[0], q.shape[1], -1)
        source = torch.cat((.45 * h, avg, avg), -1)
        z, v = self.command(source, previous, weights)
        return z[:, -1], v

    def voice(self, context, z, appearance):
        sensory = torch.cat((z, (2 * appearance-1).repeat(1, 8)), -1)
        x = self.to_voice(sensory)
        return torch.lerp(context, x[:, :-1].tanh(), x[:, -1:].sigmoid())

    def prepare(self, q, state, rgb, fixed, command_fixed, shuffle=None):
        # A new message clocks all slow variables once.
        turn = self.hear(q, state, fixed, save=True)
        z, plan = self.plan(q, turn, state.intention, command_fixed)
        drive = self.to_hand(z)
        eye = self.hand.sense(rgb, drive if shuffle is None else drive[shuffle])
        st = Body(turn.state.voltage, turn.state.matrix, plan, state.motion)
        return turn._replace(context=self.voice(turn.context, z, eye.appearance), state=st), eye

    def frame(self, state, rgb):
        # The same held intent can be read on any new frame between words.
        z = state.intention
        if self.arm == "C":
            z = (z * self.command.physical()[3]).tanh()
        return self.hand.sense(rgb, self.to_hand(z))

    def tick(self, state, hand, eye, motor_weights=None):
        # One event of simulated motor time. Reuse the retinal current while
        # the display and drive remain constant. The hand always feeds back.
        move, velocity, voltage = self.hand.step(eye, hand[:, None], state.motion, motor_weights)
        return move[:, 0], velocity[:, 0], state._replace(motion=voltage)

    def forward(self, q, rgb, hand, gold):
        # All four message steps are on the same model. No gradient is
        # needed for frozen input, memory and language parameters.
        fixed = self.physical()
        with torch.no_grad():
            heard = self.hear(q, weights=fixed)
        z, plan = self.plan(q, heard)
        eye = self.hand.sense(rgb, self.to_hand(z))
        move, velocity, _ = self.hand.step(eye, hand)
        last = heard._replace(context=self.voice(heard.context[q.shape[1]-1::q.shape[1]], z, eye.appearance),
                              spelling=heard.spelling[q.shape[1]-1::q.shape[1]])
        lp = self.logprob(last, gold, fixed)
        use = gold[..., 0].ne(0)
        return move, velocity, -(lp * use).sum() / use.sum()


def make(kind, arm, seed, c, device, initial=True):
    torch.manual_seed(seed + 69061)
    net = Hand(arm, single=True) if kind == "hand" else Joint(arm, c, seed, initial)
    return net.to(device)


def checkpoint(kind, name):
    return WORK / f"J1_{kind}_{name}.pt"


def loaded(kind, name, c, device):
    obj = torch.load(checkpoint(kind, name), weights_only=True, map_location="cpu")
    net = make(kind, name[0], int(name[1]), c, device, False)
    net.load_state_dict(obj["model"], strict=True)
    return net.eval(), obj["meta"]


class JointStream(Stream):
    def __init__(self, net, codec):
        super().__init__(net, codec)
        self.command_fixed = net.command.physical()
        self.motor_fixed = net.hand.cells.physical()

    def observe(self, prompts, state=None, frame=None, shuffle=None):
        if state is None:
            state = self.net.start(len(prompts))
        return self.net.prepare(self.tensor(prompts), state, frame, self.fixed, self.command_fixed, shuffle)

    def step(self, prompts, state=None):
        # The language-only panel uses a blank frame. The hand's state
        # has no upstream effect on language when the picture is blank.
        return self.observe(prompts, state)[0]

    def likelihood(self, prompts, gold):
        turn = self.step(prompts)
        x = torch.tensor([answer(self.c, line) for line in gold], dtype=torch.int32, device=self.device)
        ll = self.net.logprob(turn, x, self.fixed)
        return (-(ll * x[..., 0].ne(0)).sum(1) / math.log(2)).tolist()
