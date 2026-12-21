"""RELEVANCE. One additional field in the same electrical history."""
import torch
from torch import nn
from notepad_cell import CurrentDesk,FIELD,STEPS
from consult_cell import currents
from relevance_cases import VARIANTS

CHARGES=24
WORDS=16
VISIBLE=FIELD+2+STEPS
WIDTH=VISIBLE+WORDS
VOCAB=4096
BOUND=36.


class Context(nn.Module):
    def __init__(self,variant):
        super().__init__()
        assert variant in VARIANTS
        self.gain=float(variant=="lasting")
        self.lexicon=nn.Embedding(VOCAB,WORDS,padding_idx=0)
        self.drive=nn.Linear(WIDTH,CHARGES*2)
        self.join=nn.Linear(WIDTH+CHARGES,32)
        self.destination=nn.Linear(32,4)
        nn.init.zeros_(self.destination.weight)
        nn.init.zeros_(self.destination.bias)

    def advance(self,old,features,ids,prior):
        n=ids.ne(0).sum(-1,keepdim=True)
        text=self.lexicon(ids).sum(-2)*n.float().clamp_min(1).rsqrt()
        x=torch.cat((features,text),-1)
        amount,proposal=self.drive(x).chunk(2,-1)
        source=self.gain*prior
        activity=source+amount.sigmoid()*(proposal.tanh()-source)
        delta=self.destination(self.join(torch.cat((x,activity),-1)).tanh())
        return old+BOUND*(delta/BOUND).tanh(),activity

    def forward(self,old,features,ids):
        state=features.new_zeros(len(features),CHARGES)
        scores=[]
        for j in range(features.shape[1]):
            choice,state=self.advance(old[:,j],features[:,j],ids[:,j],state)
            scores.append(choice)
        return torch.stack(scores,1)


class Return(CurrentDesk):
    def __init__(self,base,field):
        super().__init__(base.body,base.region,base.port)
        self.context=field

    def scan(self,raw,history,view):
        spine=history[:-1] if history else ()
        old,tail,_,signal=currents(self,raw,spine,view)
        memory=history[-1][0] if history else signal.new_zeros(1,CHARGES)
        values=list(self.port.encode(raw)) if len(raw) else [0]
        ids=torch.tensor([values],dtype=torch.long)
        choice,new=self.context.advance(old,signal,ids,memory)
        return choice[0].softmax(-1),tail+((new,),)

    def forward(self,x,history):
        # A typed piece does update the ordinary circuitry. Only another
        # printed utterance advances the proposed source charges.
        scores,h=super().forward(x,history[:-1])
        return scores,h+history[-1:]


def transfer(start,other):
    page,cursor=start
    borrowed=other[0].language[-1][0]
    assert borrowed.shape==(1,CHARGES)
    return page._replace(language=page.language[:-1]+((borrowed.clone(),),)),cursor
