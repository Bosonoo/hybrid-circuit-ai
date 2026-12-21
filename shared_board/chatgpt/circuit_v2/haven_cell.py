"""HAVEN. Protect selected state on the circuit's own Wait without withholding any proposal."""
import torch
import copy
from torch import nn
from remit_cell import contacts,sheets
from inset_cell import Pins
from parchment_cell import Desk
from doorway_cell import THRESHOLD
from afterimage_cell import Retina


def review(menu,prior,view,voltage):
    # Exact original desk convention, including its neutral zone.
    action=int(menu.argmax()) if float(menu.max())>=THRESHOLD else 2
    return bool(prior and not view and action==2 and prior[-1][3].item()>0 and voltage<=0.)


def keep(prior,now):
    assert len(prior[-1])==len(now[-1])==6
    b,t=prior[-1],now[-1]
    return now[:-1]+((b[0],t[1],t[2],b[3],b[4],b[5]),)


class Haven(Desk):
    def __init__(self,parent,judge,rule,contact):
        super().__init__(parent,judge)
        self.selector=contact
        self.rule=rule
        # The zero word embeddings cannot inform the decision. Only the
        # unsigned integer labels of printable input pieces are used.
        self.wires=Pins(torch.zeros(4096,32),parent.port)
        assert (contact is None)==(rule in ("ordinary","always"))

    def voltage(self,raw):
        if self.selector is None:
            return 1. if self.rule=="ordinary" else -1.
        cue=contacts(sheets([self.wires.encode(raw)]))
        return float(self.selector(cue)[0])

    def pulse(self,raw,history,view):
        menu,now=super().scan(raw,history,view)
        score=self.voltage(raw) if not view else 1.
        hold=review(menu,history,view,score)
        return menu,keep(history,now) if hold else now,dict(score=score,hold=int(hold))

    def scan(self,raw,history,view):
        return self.pulse(raw,history,view)[:2]


def attach(w,judge,k,contact):
    target=copy.copy(w.desk)
    target.net=Haven(w.net,judge,k,contact).requires_grad_(False).eval()
    return Retina(target,True)
