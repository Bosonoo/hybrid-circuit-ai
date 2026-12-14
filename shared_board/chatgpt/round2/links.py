"""P1R. A trainable symmetric set of links inside the existing Pulse step."""
import sys
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import Q, WORK
from pulse import Pulse, sizes, D, count

RANK = 24


class LinkState(NamedTuple):
    voltage: torch.Tensor
    matrix: torch.Tensor
    bond: torch.Tensor


def combine(rotation,deposit,old=None,save=False):
    """Inclusive scan of Z' = R Z R^T + B. Exactly the online rule for T=1."""
    k = 1
    while k<rotation.shape[1]:
        a = rotation[:,k:]
        left = a @ deposit[:,:-k] @ a.transpose(-1,-2)
        deposit = torch.cat((deposit[:,:k],deposit[:,k:]+left),1)
        rotation = torch.cat((rotation[:,:k],a @ rotation[:,:-k]),1)
        k *= 2
    if old is not None:
        deposit = deposit + rotation @ old[:,None] @ rotation.transpose(-1,-2)
    return deposit,deposit[:,-1] if save else None


class Links(Pulse):
    """The addresses and operation strengths are all learned from reply losses.

    The rank-one reflection is an architectural bias, not a learned algorithm.
    For unit vectors a,b an exact reflection in a-b interchanges them. A
    partial gate can also damp a direction. No named vector is supplied.
    """
    def __init__(self,*args):
        super().__init__(*args)
        self.address = nn.Linear(D,RANK,bias=False)
        self.salience = nn.Linear(D,1,bias=False)
        self.control = nn.Linear(D,3)
        self.current = nn.Linear(RANK,self.widths[1],bias=False)
        self.register_buffer("ramp",torch.arange(Q)[None,None]*torch.tensor([[-.56],[.56]])[None])
        self.register_buffer("eye",torch.eye(RANK))
        nn.init.zeros_(self.salience.weight)
        nn.init.normal_(self.control.weight,std=.025)
        with torch.no_grad():
            self.control.bias.copy_(torch.tensor([-.65,-.9,-.85]))
        self.probe = None

    def start(self,n):
        return LinkState(*super().start(n),self.pos.new_zeros(n,RANK,RANK))

    def bonds(self,q,old=None,save=False):
        b,t = q.shape[:2]
        ids = q[...,0].long().flatten(0,1)
        x = self.wires(ids).tanh()
        gates = (2.*self.control(x.sum(1))).sigmoid().reshape(b,t,3,1)
        write,turn,read = gates.unbind(2)
        logits = 6.*self.salience(x).transpose(1,2) + self.ramp
        weights = logits.masked_fill(ids[:,None].eq(0),-1e4).softmax(-1)
        keys = F.normalize(self.address(x),dim=-1,eps=.03)
        pooled = F.normalize(weights @ keys,dim=-1,eps=.05)
        a,z = pooled.reshape(b,t,2,-1).unbind(2)
        axis = F.normalize(a-z,dim=-1,eps=.08)
        question = F.normalize(a+z,dim=-1,eps=.08)
        if self.probe=="steady":
            turn = torch.zeros_like(turn)
        rotation = self.eye - (2.*turn*axis).unsqueeze(-1)*axis.unsqueeze(-2)
        deposit = (write*a).unsqueeze(-1) * z.unsqueeze(-2)
        bond,new = combine(rotation,deposit+deposit.transpose(-1,-2),old,save)
        signal = (bond @ question.unsqueeze(-1)).squeeze(-1)
        return signal,read,new

    def hear(self,q,state=None,weights=None,save=False):
        turn = super().hear(q,state,weights,save)
        signal,gate,bond = self.bonds(q,None if state is None else state.bond,save)
        context = turn.context
        if self.probe!="silent":
            h = context[:,:self.widths[1]]
            # A bounded input at the same contacts that feed both speech layers.
            # This population has no word logits, reply state or second voice.
            contribution = (5.*self.current(signal.flatten(0,1))).tanh()
            h = torch.lerp(h,contribution,.52*gate.flatten(0,1))
            context = torch.cat((h,context[:,self.widths[1]:]),-1)
        return turn._replace(context=context,state=LinkState(*turn.state,bond))


def start_links(name,c,device,trained=False):
    arm = name[0]
    seed = int(name[1])
    torch.manual_seed(seed+115)
    ni,no = len(c.inp),len(c.lex)
    net = Links(arm,ni,no,sizes(ni,no)[arm])
    source = f"P1R_{name}" if trained else f"L1R_{name}_mixed"
    raw = torch.load(WORK/(source+".pt"),map_location="cpu",weights_only=True)
    missing,unexpected = net.load_state_dict(raw["model"],strict=trained)
    if not trained:
        assert sorted(missing)==sorted(["ramp","eye","current.weight","address.weight","control.bias",
                                          "control.weight","salience.weight"]) and not unexpected
        assert raw["meta"]["arm"]==arm and raw["meta"]["seed"]==seed
    else:
        assert raw["meta"]["name"]==name and raw["meta"]["params"]==count(net)
    return net.to(device).eval(),raw["meta"]
