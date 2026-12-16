"""R3IR. Two persistent verb voltages implement a learned reuse decision."""
from pathlib import Path
import sys
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from intent_unit import MotorIntent, WIDTHS


class Reuse(MotorIntent):
    """Point and press have independent support, retained between utterances.

    Select one of five currents on each new utterance. Reusing an action
    is a possible connection with no direct label. The logits learn from
    final intent and the presence of a hue somewhere on the line.
    """
    def __init__(self, arm):
        super().__init__(arm)
        t, width, _ = WIDTHS[arm]
        self.action = nn.Linear(width, 5)
        self.detector = nn.Linear(t, 3)
        self.c = 2
        self.n = self.c + self.p + 7
        self.register_buffer("amplitude", torch.zeros(()))

    def listen(self, ids, v=None):
        ids = self.letters[ids.long()]
        n, t, length, _ = ids.shape
        word = self.embed(ids).tanh().flatten(-2)
        event = word.reshape(n*t*length, 1, -1)
        hidden, _ = self.token(event.expand(-1, 2, -1).contiguous())
        evidence = hidden[:, -1].reshape(n*t, length, -1)
        score = self.pick(evidence).transpose(1, 2)
        quiet = ids.eq(0).all(-1).reshape(n*t, 1, length)
        selected = score.masked_fill(quiet, -1.e4).softmax(-1) @ evidence
        hidden, _ = self.request(selected.flatten(1)[:,None].expand(-1,2,-1).contiguous())
        logits = self.action(hidden[:,-1]).reshape(n,t,5)
        # Max response to each colour on the line. Each word sees only
        # its own spelling. The zero rail is an unlabelled background.
        responses = self.detector(evidence).masked_fill(quiet.transpose(1,2), -1.e4).amax(1)
        target = torch.cat((responses.new_zeros(n*t,1), responses),-1).reshape(n,t,4)
        gain = 1. if self.training else 3.
        evidence = (gain*target).softmax(-1)
        directives = (gain*logits).softmax(-1)
        if v is None:
            v = logits.new_zeros(n,2)
        result = []
        for d,h in zip(directives.unbind(1),evidence.unbind(1)):
            reserve, stop, aim, touch, carry = d.unbind(-1)
            prior = v.sum(1)
            missing = h[:,0]
            # A new utterance that has no target inhibits an armed action.
            # Otherwise route to the pre-existing hand when appropriate.
            free = reserve*(1-prior*missing)
            active = torch.stack((aim,touch),-1) + carry[:,None]*v
            v = active*(1-missing[:,None])
            # Absorb rejected action currents. Derive from the nonnegative
            # terms directly instead of subtracting nearly equal numbers.
            inhibit = (stop + carry*(1-prior).clamp_min(0) +
                       missing*(active.sum(1)+reserve*prior))
            result.append(torch.cat((free[:,None],inhibit[:,None],v),-1))
        return torch.stack(result,1), target, v

    def advance(self, ids, prev):
        z, _, pressure = prev.split((self.c, 7, self.p), -1)
        action, hue, v = self.listen(ids,z)
        gate = action[:,0]
        colour = (3*hue[:,0,1:]).softmax(1)
        return torch.cat((v,gate,colour,pressure*gate[:,:1]),-1)
