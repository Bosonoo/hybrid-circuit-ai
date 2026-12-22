"""DUPLEX. Shared signed word contacts. The two inputs have no words or source IDs at query time."""
from pathlib import Path
import sys
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inset_cell import Inset,Pins,sheets,ascii_light,DIGITS,LINES,ROWS,TOTAL,KEY,Sheet

SPAN=ROWS//2


def units(net):
    return sum(t.numel() for t in net.parameters())


def phase(mode,sham):
    if mode=="plain":
        return None
    if mode=="scramble":
        return sham
    if mode in ("signed","off","cross"):
        return torch.full_like(sham,{"signed":1,"off":0,"cross":-1}[mode])
    raise ValueError(mode)


class Filter(Inset):
    """The input surface is observable. No source hint is supplied with a question."""
    def __init__(self,kind="local"):
        super().__init__()
        self.kind=kind
        if kind=="gru":
            # Same five-word footprint. The comparison uses a GRU for the local key only.
            del self.local
            self.near=nn.GRU(48,KEY,batch_first=True)
        else:
            assert kind=="local"

    def contact(self,x,token,sign):
        x=x[:,:SPAN]
        token=token[:,:SPAN]
        if sign is not None:
            x=x.clone()
            x[:,:,-2]=x[:,:,-1]*sign[:,None]
        z=F.pad(self.signals(x),(0,0,2,2))
        group=torch.cat([z[:,k:k+SPAN] for k in range(5)],dim=-1)
        if self.kind=="local":
            code=self.local(group).tanh()
        else:
            _,last=self.near(group.reshape(-1,5,48))
            code=last[0].reshape(len(x),SPAN,KEY)
        letters=self.alphabet[token]*token.ne(0).unsqueeze(-1)
        return torch.cat((code*x[:,:,-1:],letters.flatten(2)),-1)

    def update(self,state,shown,side,sign):
        # One surface at a time. The unaddressed half retains its actual previous contents.
        assert state.shape[1:]==(ROWS,TOTAL)
        assert side in (0,1)
        tag=sign if side==0 or sign is None else -sign
        new=self.contact(*shown,tag)
        if side==0:
            return torch.cat((new,state[:,SPAN:]),1)
        return torch.cat((state[:,:SPAN],new),1)

    def load_pair(self,pair,tag):
        start=self.initial(len(pair[0].x))
        before=self.update(start,pair[0],0,tag)
        return self.update(before,pair[1],1,tag)

    def hear(self,state,q):
        assert q.ndim==4
        n,questions=q.shape[:2]
        hold=state[:,None].expand(n,questions,ROWS,TOTAL).flatten(0,1)
        return self.attend(hold,q.flatten(0,1))


def cost(net,reading,labels):
    # Supervise only each desired piece and the first stop. No row, source or visibility target.
    labels=labels.flatten(0,1)
    include=labels.ne(0)
    charge=net.alphabet[labels]
    return (((reading.value-charge).square().mean(-1)*include).sum(1)/include.sum(1)).mean()


def outcome(net,reading,target):
    """Full vocabulary through the first stop, exact ties and near-ties fail."""
    assert target.ndim==3 and target.shape[-1]==DIGITS
    cut=target.ne(0)
    assert target.eq(3).sum(-1).eq(1).all()
    voltage=4*F.linear(reading.value,net.alphabet)
    vals,ids=voltage.topk(2,-1)
    raw=ids[:,:,0].reshape_as(target)
    clear=(vals[:,:,0]-vals[:,:,1]>1.e-6).reshape_as(cut)
    correct=((raw.eq(target)&clear)|~cut).all(-1)
    wrong_source=target.roll(3,1)
    assert target.shape[1]==6
    donor=((raw.eq(wrong_source)&clear)|wrong_source.eq(0)).all(-1)
    assert not (correct&donor).any()
    return correct,donor,((~clear)&cut).any(-1)


def report(net,bank,questions,target):
    read=net.hear(bank,questions)
    yes,flip,ties=outcome(net,read,target)
    whole=read.evidence.view(len(bank),6,2,SPAN)
    source=whole.sum(-1)
    ids=torch.tensor([0,0,0,1,1,1],device=bank.device)
    origin=(source[:,:,0]-source[:,:,1])*(1.-2.*ids)
    return dict(exact=yes,opposite=flip,tie=ties,side=origin.gt(1.e-6))
