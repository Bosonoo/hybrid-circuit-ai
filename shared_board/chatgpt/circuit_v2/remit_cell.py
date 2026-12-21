"""REMIT. An additive signed current into the writer's existing page permission."""
import torch
from torch import nn

from inset_cell import ascii_light,sheets,ROWS,TOTAL
from inset_body import Writing


def contacts(cue):
    digits=cue.pieces.long().flatten(1)
    # Sorting makes the sum exactly invariant to reordering in float32.
    # Reserved signs and unused positions always have zero drive.
    return digits.masked_fill(digits<8,0).sort(-1).values


class Control(nn.Module):
    def __init__(self):
        super().__init__()
        self.strength=nn.Parameter(torch.zeros(4096))
        self.offset=nn.Parameter(torch.zeros(1))

    def forward(self,digits):
        visible=digits.ge(8)
        drive=(self.strength[digits]*visible).sum(-1)
        return self.offset+drive/visible.sum(-1).float().clamp_min(1.).sqrt()


class Active(Writing):
    def __init__(self,reader,port,pins,field,control):
        super().__init__(reader,port,pins,field)
        self.control=control

    def query(self,state,requests):
        s,bank=state[:-1],state[-1][0]
        visible=[ascii_light(q) for q in requests]
        cue=sheets([self.pins.encode(x) for x in visible])
        field=self.field.attend(bank.view(-1,ROWS,TOTAL),cue.x)
        gate=self.control(contacts(cue))
        field=field._replace(enable=gate)
        next_text=[[1,*self.reader.tokens(q),3,2] for q in requests]
        ordinary,body=self.reader.advance(next_text,s)
        logits=self.field.combine(ordinary,self.field.currents(field),0)
        new=bank,field.value.flatten(1),gate[:,None],field.release[:,None],field.level[:,None].gt(0.).float()
        return logits,body+(new,)
