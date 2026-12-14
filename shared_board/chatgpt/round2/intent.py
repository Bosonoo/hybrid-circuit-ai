"""Learn a distributed, clocked movement intention from ordinary word and letter inputs."""
import torch
from torch import nn

from lessons import L, W
from pulse import Charge, Recurrent, D


class Intention(nn.Module):
    """An impulse starts a delay line in the model. Its current taps modulate
    the same displacement receptors that respond to an external picture.
    No step, shape label, trajectory or pen switch comes from the outside.
    """
    def __init__(self, arm, context, duration, width):
        super().__init__()
        self.duration = duration
        # An identical word detector at every token. No address for any shape.
        self.letters = nn.Embedding(L, 12, padding_idx=0)
        self.encode = nn.Linear(W*12, 48)
        self.units = (Charge if arm=="C" else Recurrent)(48+D, width, fast=True)
        self.focus = nn.Linear(width, 1)
        self.shortcut = nn.Linear(context, 8)
        features = width + 8
        self.link = nn.Linear(features, 1)
        self.address = nn.Linear(features, 2 * duration)
        self.rails = nn.Linear(features, 3 * duration)
        self.say = nn.Linear(features, context)
        self.response = nn.Linear(features, 1)
        self.log_gain = nn.Parameter(torch.tensor(.75))
        with torch.no_grad():
            nn.init.normal_(self.address.weight, std=.001)
            self.address.bias.zero_()
            self.rails.bias.view(duration,3)[:,:2].fill_(.8)
            self.response.bias.fill_(-1.5)

    def forward(self, codes, wires, context, fixed=None):
        """Generate all internal currents at a message event. Only the active tap affects the hand."""
        b, q = wires.shape[:2]
        letters = self.letters(codes[..., 2:].long()).flatten(-2)
        local = self.encode(letters).tanh()
        sense = torch.cat((local, wires), -1).flatten(0,1)
        signal = self.units(sense[:,None], params=fixed)[0].reshape(b,q,-1)
        odds = self.focus(signal).squeeze(-1)
        attn = odds.masked_fill(codes[...,0]==0, -1.e4).softmax(-1)
        pooled = (attn[:,None] @ signal).squeeze(1)
        z = torch.cat((pooled, .10*self.shortcut(context).tanh()), -1)
        loc = self.address(z).view(b,self.duration,2)
        mass, urge, pen = self.rails(z).view(b,self.duration,3).unbind(-1)
        program = torch.cat((loc, mass.tanh()[...,None], urge.tanh()[...,None], pen[...,None]), -1)
        voice = torch.lerp(context, self.say(z).tanh(), self.response(z).sigmoid())
        return program, self.link(z).sigmoid(), voice

    def drive(self, hand, eye, program, link, origin, axes, pos, voltage=None, fixed=None):
        """Mix imagined and sensed drive upstream of the frozen motion cells.
        Each step produces a movement and velocity through the same output as J1.
        """
        centre = origin[:,None] + program[..., :2] @ axes
        delta = (2. + 2.5*self.log_gain.sigmoid()) * (centre-pos)
        imagined = (delta[...,None]/hand.gains).tanh().flatten(-2)
        imagined = torch.cat((imagined, program[...,2:3].expand(-1,-1,8),
                              program[...,3:4].expand(-1,-1,8)), -1)
        seen = ((eye.point[:,None]-pos)[...,None]/hand.gains).tanh().flatten(-2)
        extra = torch.cat(((2*eye.appearance[:,3:]-1).expand(-1,8), eye.request.expand(-1,8)), -1)
        seen = torch.cat((seen, extra[:,None].expand(-1,seen.shape[1],-1)), -1)
        gates = torch.lerp(seen, imagined, link[:,None])
        features, last = hand.cells(gates, voltage, fixed)
        y = hand.movement(features)
        return y[...,0], 6.*y[...,1:].tanh(), program[...,4], last
