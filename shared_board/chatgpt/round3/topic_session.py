"""R3Y. One sequential state for sensory responses and the native speaker."""
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from topic import TOPIC, encode, render
from topic_train import restore as input_stage
from timed_current import Scoped,restore as router
from long_visit import Player,ALPHABET,prompt,digest,weights


class Continuity(Scoped):
    def __init__(self,source,dev,selector,ear):
        super().__init__(source,dev,selector)
        self.ear=ear

    def initial(self,b):
        return (*super().initial(b),torch.zeros(b,TOPIC,device=self.dev))

    def step(self,x,state,extras=None):
        scores,new,trace=super().step(x,state[:12])
        # The existing two-newline delimiter clears the topic as well.
        end=(state[11] & x.eq(0))[:,None]
        return scores,(*new,torch.where(end,0.,state[12])),trace

    def listen(self,state,idx,raw):
        ids=encode(raw,self.dev)
        prior=state[12].index_select(0,idx)
        accept,word,pattern,after=self.ear.hear(ids,prior)
        state[12].index_copy_(0,idx,after)
        report=torch.cat((accept.gt(0).long()[:,None],word[:,None],pattern),1).tolist()
        lines=[render(a,*z[:2],z[2:]) for a,z in zip(raw,report,strict=True)]
        return lines,self.message(state,idx,encode(lines,self.dev))


def build(tag,dev,raw=False,source=None,ear=input_stage):
    base=weights(int(tag[-1])) if source is None else source
    bank=router(tag,dev)
    return (Scoped(base,dev,bank) if raw else Continuity(base,dev,bank,ear(tag,dev)))


def receive(player,rows,raw):
    model=player.net
    idx=torch.as_tensor(rows,device=model.dev,dtype=torch.long)
    if hasattr(model,"listen"):
        return model.listen(player.state,idx,raw)
    return raw,model.message(player.state,idx,encode(raw,model.dev))


def converse(player,panel,boundaries=(),take=None,source=None,details=False):
    """Send each line once, at its own arrival. Never read its answer here.

    For a controlled intervention only, replace the pre-line topic with
    the other twin's recorded topic before processing that same question.
    """
    n=len(panel)
    assert n==player.b and (source is None or take is not None)
    player.reset()
    b=player.net.dev
    by=[[] for _ in panel]
    stop=[[] for _ in panel]
    text=[""]*n
    rendered=[[] for _ in panel]
    choices=[[] for _ in panel]
    steps=[0]*n
    pending=[[] for _ in panel]
    request=set(range(n))
    # At end of a turn the selected newline reaches the model before
    # any part of the following question, even on asynchronous lanes.
    current=torch.zeros(n,dtype=torch.long)
    saved=None
    if take is not None:
        saved=torch.full_like(player.state[12],float("nan"))
    opened=n
    tick=0
    while opened:
        rows=sorted(i for i in request if not pending[i])
        if rows:
            ask=[panel[i][len(by[i])][0] for i in rows]
            changers=[i for i in rows if len(by[i])==take]
            if changers:
                assert saved is not None
                idx=torch.tensor(changers,device=b)
                saved.index_copy_(0,idx,player.state[12].index_select(0,idx))
                if source is not None:
                    player.state[12].index_copy_(0,idx,source.index_select(0,idx))
            lines,codes=receive(player,rows,ask)
            for i,line,code in zip(rows,lines,codes.tolist(),strict=True):
                rendered[i].append(line)
                choices[i].append(code)
                pending[i]=prompt(line)[::-1]
                request.remove(i)
                steps[i]=0
        for i in range(n):
            if pending[i]:
                current[i]=pending[i].pop()
        next_id=player(current).cpu().tolist()
        tick+=1
        for i,v in enumerate(next_id):
            if pending[i] or i in request or len(by[i])==len(panel[i]):
                continue
            steps[i]+=1
            finished=v==0 or steps[i]==96
            current[i]=0 if finished else v
            if not finished:
                text[i]+=ALPHABET[v]
                continue
            by[i].append(text[i])
            text[i]=""
            stop[i].append(v!=0)
            if len(by[i])<len(panel[i]):
                request.add(i)
                pending[i]=[0]*(1+int(len(by[i]) in boundaries))
            else:
                opened-=1
    if saved is not None:
        assert torch.isfinite(saved).all()
        if source is not None:
            assert torch.allclose(saved,source.roll(n//2,0),atol=1.e-4)
    flags=["".join("1" if x==q[1] and not s else "0"
                   for x,q,s in zip(guess,story,caps,strict=True))
           for story,guess,caps in zip(panel,by,stop,strict=True)]
    count=digest(panel,by,stop)
    record=dict(beats=tick,outcomes=flags,**count)
    if details:
        record.update(sentences=by,limits=stop,inputs=rendered,choices=choices)
    return record,saved
