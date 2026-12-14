"""D1. One state and the same talking, pointing and drawing circuit at inference."""
from pathlib import Path
import sys
from typing import NamedTuple

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lessons import WORK
from joint import Joint, JointStream, Sight
from pulse import RETURN
from intent import Intention

TAPS = 112
UNITS = dict(C=128, G=104)


class StudioState(NamedTuple):
    voltage: torch.Tensor
    matrix: torch.Tensor
    intention: torch.Tensor
    motion: torch.Tensor
    program: torch.Tensor
    link: torch.Tensor
    origin: torch.Tensor
    axes: torch.Tensor
    pulse: torch.Tensor


class Studio(Joint):
    def __init__(self, arm, c, seed, initial=True):
        super().__init__(arm, c, seed, False)
        if initial:
            weights = torch.load(WORK/f"J1R_joint_{arm}{seed}.pt", weights_only=True, map_location="cpu")
            self.load_state_dict(weights["model"], strict=True)
        self.requires_grad_(False)
        torch.manual_seed(seed+99179)
        self.ink = Intention(arm, self.widths[1]+RETURN, TAPS, UNITS[arm])

    def geometry(self, n):
        # The same default centre, frame and scale for every ordinary message.
        origin = self.pos.new_full((n,2),64.)
        axes = torch.eye(2,device=self.pos.device)[None].repeat(n,1,1)*16.
        return origin, axes

    def start(self, n):
        core = super().start(n)
        zero = self.pos.new_zeros
        return StudioState(*core, zero(n,TAPS,5), zero(n,1), *self.geometry(n), zero(n,TAPS))

    def decide(self, last, context, physical=None):
        word = self.wires(last[...,0].long()).tanh()
        return self.ink(last, word, context, physical)

    def listen_once(self, q, state, rgb, fixed, command_fixed, ink_fixed, geometry=None, shuffle=None):
        turn, eye = self.prepare(q, state, rgb, fixed, command_fixed, shuffle)
        program, link, voice = self.decide(q[:,-1], turn.context, ink_fixed)
        origin, axes = self.geometry(len(q)) if geometry is None else geometry
        pulse = program.new_zeros(len(q),TAPS)
        pulse[:,0] = 1.
        st = StudioState(*turn.state,program,link,origin,axes,pulse)
        return turn._replace(context=voice,state=st), eye

    def event(self, state, hand, eye, motor_weights=None):
        # The impulse travels one tap per tick. A terminal tap holds until
        # another message. No environment clock or answer feedback.
        active = state.pulse[:,None] @ state.program
        move, velocity, pen, last = self.ink.drive(self.hand, eye, active, state.link, state.origin, state.axes,
                                                  hand[:,None], state.motion, motor_weights)
        pulse = F.pad(state.pulse[:,:-1],(1,0))
        pulse[:,-1] += state.pulse[:,-1]
        return move[:,0], velocity[:,0], pen[:,0], state._replace(motion=last,pulse=pulse)

    def tick(self, state, hand, eye, motor_weights=None):
        move, velocity, _, changed = self.event(state,hand,eye,motor_weights)
        return move, velocity, changed

    def forward(self, q, frame, origin, axes, pos, gold):
        # The previous layers of the same model are frozen. Derivatives
        # through the physical motor and voice still reach the new cells.
        with torch.no_grad():
            fixed = self.physical()
            all_turns = self.hear(q,weights=fixed)
            z, _ = self.plan(q, all_turns)
            eye = self.hand.sense(frame, self.to_hand(z))
            last = slice(q.shape[1]-1,None,q.shape[1])
            old = self.voice(all_turns.context[last], z, eye.appearance)
        program, link, voice = self.decide(q[:,-1],old)
        move, velocity, pen, _ = self.ink.drive(self.hand,eye,program,link,origin,axes,pos)
        final = all_turns._replace(context=voice,spelling=all_turns.spelling[last])
        lp = self.logprob(final,gold,fixed)
        use = gold[...,0].ne(0)
        return move,velocity,pen,-(lp*use).sum()/use.sum()


class StudioStream(JointStream):
    def __init__(self, net, codec):
        super().__init__(net,codec)
        self.ink_fixed = net.ink.units.physical()

    def observe(self, prompts, state=None, frame=None, shuffle=None, geometry=None):
        if state is None:
            state = self.net.start(len(prompts))
        if geometry is not None:
            geometry = tuple(torch.as_tensor(x,device=self.device,dtype=torch.float32) for x in geometry)
        return self.net.listen_once(self.tensor(prompts),state,frame,self.fixed,self.command_fixed,
                                    self.ink_fixed,geometry,shuffle)

    def advance(self, hand, state, frame=None):
        z = state.intention
        if self.net.arm=="C":
            z = (z*self.command_fixed[3]).tanh()
        eye = self.net.hand.sense(frame,self.net.to_hand(z))
        return self.net.event(state,hand,eye,self.motor_fixed)


def load_studio(name,c,device,prefix="D1"):
    obj = torch.load(WORK/f"{prefix}_{name}.pt",weights_only=True,map_location="cpu")
    model = Studio(name[0],c,int(name[1]),False)
    model.load_state_dict(obj["model"],strict=True)
    return model.to(device).eval(),obj["meta"]
