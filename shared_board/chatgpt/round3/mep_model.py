"""R3MEP. A bounded circuit whose action is chosen before the future is visible."""
from pathlib import Path
import sys
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from gesture_model import Unit
from mep_world import World,AT,ROWS,CHARS,WORDS,consequences,basis

CODE="R3MEP"
ARMS="ABCDFHS"
TAGS=tuple(k+t+s for s in "123" for t in ARMS for k in "CG")
WIDTH={"C":(32,36,64,48),"G":(24,24,44,33)}
SIGNALS=CHARS*6
ADDRESS=SIGNALS+64
VALUE=12
BANK=ADDRESS+VALUE+1


class Trace(NamedTuple):
    literal:torch.Tensor
    word:torch.Tensor
    summary:torch.Tensor
    icon:torch.Tensor
    effect:torch.Tensor
    write:torch.Tensor
    present:torch.Tensor
    alternative:torch.Tensor


class Answer(NamedTuple):
    logits:torch.Tensor
    thought:torch.Tensor
    influence:torch.Tensor


def spelling(x):
    # Five bits plus an active contact per letter. Zero means no letter.
    d=torch.arange(5,device=x.device)
    mask=x.ne(0).float()[...,None]
    binary=(x[...,None]>>d&1).float()*2.-1.
    return torch.cat((mask,binary*mask),-1).flatten(-2)


def packed(x):
    # A reversible representation of all ten ordered letters, no truncation.
    return (x.long()*(32**torch.arange(CHARS,device=x.device))).sum(-1)


def block(family,n,w,out):
    return nn.Sequential(Unit(family,n,w),nn.Linear(w,out))


class Editor(nn.Module):
    def __init__(self,family):
        super().__init__()
        token,eye,body,predict=WIDTH[family]
        self.hear=block(family,64,token,13)
        self.eye=block(family,48,eye,12)
        self.body=block(family,89,body,32)
        self.drive=nn.Linear(32,3)
        self.future=block(family,59,predict,36)
        centre,axes=basis()
        self.register_buffer("centre",centre)
        self.register_buffer("axes",axes)
        self.register_buffer("order",torch.arange(WORDS))
        self.register_buffer("choices",torch.eye(3))
        self.register_buffer("past",torch.arange(19)[None,:]<torch.tensor(AT)[:,None])

    def initial(self,n):
        return self.centre.new_zeros(n,ROWS,BANK)

    def describe(self,word,frames):
        # Pixels are the visible tool tile, the current tile and swatch
        # and two temporal views. Every utterance gets all ordered symbols.
        literal=spelling(word)
        icon,old,other,held,settled=frames.float().unbind(-2)
        active=word[...,0].ne(0)
        length=word.ne(0).float().mean(-1)
        ix=self.order.expand_as(active)
        end=active.sum(-1,keepdim=True)-1
        flags=torch.stack((length,ix==0,ix==end,ix/(WORDS-1)),-1)
        signal=self.hear(torch.cat((literal,flags),-1))
        gain=signal[...,0].masked_fill(~active,-1000.).softmax(-1)
        key=(gain[...,None]*literal).sum(-2)
        talk=(gain[...,None]*signal[...,1:].tanh()).sum(-2)
        icon=F.normalize(icon,dim=-1)
        def patch(a,b):
            shape=(*a.shape[:-1],4,2,4,2)
            return (a-b).abs().view(shape).mean((-3,-1)).flatten(-2)
        visual=torch.cat((patch(old,held),patch(old,settled),patch(held,settled)),-1)
        effect=self.eye(visual).tanh()
        # Supplied release boundary. Only a visible change in the edited
        # tile can open one row. Neither role nor outcome is passed to it.
        write=old.ne(held).any(-1)
        return Trace(literal,F.normalize(key,dim=-1),talk,icon,effect,write,old,other)

    def row(self,p):
        return torch.cat((p.word,p.icon,p.effect,p.write[...,None].float()),-1)

    def answer(self,q,memory):
        k,c,v,live=memory.split((SIGNALS,64,VALUE,1),-1)
        similar=(q.word @ k.transpose(-2,-1)).clamp(0.,1.)
        place=(q.icon @ c.transpose(-2,-1)).clamp(0.,1.)
        # Both the visible editor and the word have to conduct.
        a=similar.pow(12)*place.pow(8)*live.transpose(-2,-1)
        w=a/a.sum(-1,keepdim=True).clamp_min(.4)
        retrieved=w @ v
        h=torch.cat((retrieved,a.amax(-1,keepdim=True),q.summary,q.icon),-1)
        thought=self.body(h).tanh()
        return Answer(self.drive(thought),thought,w)

    def step(self,memory,word,frame):
        p=self.describe(word[:,None],frame[:,None])
        ans=self.answer(p,memory)
        new=torch.cat((self.row(p),memory[:,:-1]),1)
        return torch.where(p.write[...,None],new,memory),ans,p

    def practice(self,text,frames):
        # Vectorised equivalent for this finite practice stream only.
        # No more than 16 real changes, so no eviction. No future input
        # may influence an answer. Compare against serial stepping.
        p=self.describe(text,frames)
        q=Trace(*(v[:,AT] for v in p))
        bank=self.row(p)
        rows=(bank[:,None].expand(-1,3,-1,-1)*self.past[None,:,:,None])
        ans=self.answer(Trace(*(x.flatten(0,1)[:,None] for x in q)),rows.flatten(0,1))
        return Answer(*(v.view(len(text),3,-1) for v in ans)),q

    def target(self,frame):
        return F.normalize((frame.float()-self.centre) @ self.axes,dim=-1,eps=1.e-5)

    def predict(self,z,q):
        # Predict every proposed action, on the same prefix, without
        # sending an operation or a future observation back to the body.
        old=self.target(q.present)
        new=self.target(q.alternative)
        h=torch.cat((z,old,new),-1)
        h=h[...,None,:].expand(*h.shape[:-1],3,56)
        act=self.choices.expand(*h.shape[:-1],3)
        return self.future(torch.cat((h,act),-1)).unflatten(-1,(3,12))

    def forward(self,w,arm):
        ans,q=self.practice(w.text,w.frames)
        score=ans.logits
        frames=w.frames[:,AT]
        outcome,immediate,delayed,value=consequences(frames,w.goal)
        right=(immediate&delayed).float()
        task=-(right*score.log_softmax(-1)).sum(-1).mean()
        # Same view and candidates. Regress relative branch utility only
        # when the counterfactual loss is enabled. Damaging edits cost more.
        credit=(score-score.mean(-1,keepdim=True)-(value-value.mean(-1,keepdim=True))).square().mean()
        predicted=self.predict(ans.thought,q)
        target=self.target(outcome).detach()
        if arm=="S":
            target=target.roll(1,0)
        if arm=="H":
            # Direct binary outcome at each horizon, with matched head size.
            changes=outcome.ne(q.present[...,None,None,:]).any(-1).float()
            logit=predicted[...,6:].mean(-1)-predicted[...,:6].mean(-1)
            aux=F.binary_cross_entropy_with_logits(logit,changes)
        else:
            aux=1.-F.cosine_similarity(predicted,target,dim=-1).mean()
        loss=task+.20*credit*(arm!="F")+aux*(arm in "BDHS")
        return loss,torch.stack((task.detach(),credit.detach(),aux.detach(),
              (score.argmax(-1)==w.goal).float().mean()))
