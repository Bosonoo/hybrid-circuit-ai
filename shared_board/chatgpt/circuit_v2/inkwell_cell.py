"""INKWELL. One continuous numeric state. No simulator or held-case imports."""
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from bookplate_cell import State,Visitor,read_page
from doorway_cell import THRESHOLD
from keyway_cell import line
from daybook_cell import sample
from marginalia_cell import project

RIDGE=.5
GAIN=8.


def words(x):
    z=torch.zeros(4097,dtype=torch.float64)
    z[torch.tensor(x,dtype=torch.long)]=1.
    z[-1]=1.
    return z


def train(port,examples):
    # This is a single output contact, fit on practice cues only.
    x=torch.stack([words(port.encode(np.frombuffer(s.encode("ascii"),np.uint8).astype(np.int16)-32))
                 for s,_ in examples])
    y=torch.eye(3,dtype=x.dtype)[[k for _,k in examples]]
    weights=x.T @ torch.linalg.solve(x @ x.T+RIDGE*torch.eye(len(x),dtype=x.dtype),y)
    assert weights.shape==(4097,3) and torch.isfinite(weights).all()
    levels=(GAIN*(x @ weights)).softmax(-1)
    return weights,int((levels.argmax(-1)==y.argmax(-1)).sum()),int((levels.max(-1).values>=THRESHOLD).sum())


class Transition:
    """The first piece was already proposed. A visible editor consumes it exactly once."""
    def __init__(self,author):
        self.writer=author

    def __call__(self,x,s):
        assert tuple(x.shape)==(1,1)
        if int(x[0,0])==2:
            assert len(s[-1])==1 and s[-1][0].shape==(1,4096)
            return s[-1][0][:,None],s[:-1]
        assert len(s[-1])==1 and s[-1][0].shape==(1,)
        scores,m=self.writer.net(x,s[:-1])
        return scores,m+(s[-1],)


def commit(writer,stage,letters,fresh):
    permit=torch.tensor([letters is not None],dtype=torch.bool)
    scores,s=writer.admit(stage,permit,lambda j:letters)
    return s+((fresh,),(scores,))


def select(st,scores,mask):
    k,rng=sample(scores,st.rng,mask)
    # Sample only while initiating a history. Every subsequent delivery uses
    # the same greedy rule, even after a pause. Keep the draw counter live.
    if not bool(st.language[-1][0][0]):
        k=int(scores.masked_fill(~mask,-torch.inf).argmax())
    return k,rng


class Ink(Visitor):
    def __init__(self,root,seed,kind,author,weights,pins,deny=False):
        super().__init__(root,seed,kind,Transition(author),author.port)
        self.route_weights=weights
        self.pins=pins
        self.deny=deny

    def propose(self,st,scores):
        k,rng=select(st,scores,self.port.mask)
        st=st._replace(rng=rng,memory=st.memory._replace(index=0),pending=k)
        if k==3:
            _,value=self.net(torch.tensor([[k]]),st.language)
            st=st._replace(language=value)
        return st

    def take(self,rgb,s):
        author=self.net.writer
        if s.choice==3:
            seen=read_page(self.w,rgb)
            if seen is None:
                return s._replace(closed=2)
            m=s.page.language
            ordinary,cue,fresh=m[-1]
            updated=commit(author,(ordinary,m[:-1],cue),seen,fresh)
            dest=int(s.light[:3].argmax())
            assert dest in (0,1)
            return State(s.page._replace(language=updated),s.light,dest,0,True,3,s.light)
        assert s.choice<0
        visible=line(self.w,rgb,68)
        if visible is None or not len(visible):
            return s._replace(closed=2)
        text=bytes((visible+32).astype(np.uint8)).decode("ascii")
        ids=self.port.encode(visible)
        assert ids==author.reader.tokens(text)
        levels=(GAIN*(words(ids) @ self.route_weights)).softmax(-1)
        choice=int(levels.argmax()) if float(levels.max())>=THRESHOLD else 2
        fresh=torch.tensor([float(not bool(s.page.language))])
        if bool(fresh[0]):
            _,body=author.reader.net(torch.tensor([[0]]))
        else:
            body=s.page.language[:-2]
        x,stage=author.proposed(body,[text])
        access=project(x,self.pins)
        light=torch.cat((levels,access))
        if choice!=2 and not self.deny and float(access[0])>0.:
            choice=3
            ordinary,body,cue=stage
            updated=body+((ordinary,cue,fresh),)
        elif choice==2:
            # Preserve the hearing state but make no output or paper deposit.
            updated=author.start(stage[1])+((fresh,),)
        else:
            updated=commit(author,stage,None,fresh)
        return State(s.page._replace(language=updated),light,choice,int(choice==2),
                     False,choice,light)
