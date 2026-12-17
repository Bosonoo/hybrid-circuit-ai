"""R3ASK. Verify two grounded alternatives before the teacher replies."""
import argparse
from pathlib import Path
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from ask_cell import (Settled,record,numeric,OUT,TAGS,WAIT,checksum,CODE,READS,options,
                      ASK,REPORT,DECLINE)
from settle_cell import recover,select,think
from settle_world import N,Packet,CUES,TRIALS,make,check
from ponder_cell import fingerprint
from mep_fit import store

ARMS=("original","motion","future")
DECKS=("plain","cross","blind")
SALT=(655471,814307)
EVENTS=("left","right","moved","repeated","after","missing","changed")


def hear(net,w,state,ids,signal,shift=False):
    k=CUES.index(signal)
    tail,words,rgb=(v[ids,k:k+1] for v in w.prompts)
    if shift:
        # Rotate the three visible tiles one space. No label enters the network.
        rgb=rgb.roll(15,-2)
    return net.observe(Packet(tail,words,rgb),state)


def meaningful(prompt,w):
    b=torch.arange(len(w.truth))
    # A coherent pair of visible names, independent of order. Inconsistent
    # pointer outputs are suppressed, as in the visible question.
    a=w.truth[b,1,1:4]
    c=w.truth[b,2,1:4]
    first,second=prompt[:,:,2:5].unbind(1)
    exact=lambda x,y:x.eq(y).all(-1)
    aligned=(prompt[:,:,0]==prompt[:,:,1]).all(1)&(prompt[:,:,0]<3).all(1)
    return aligned&((exact(first,a)&exact(second,c))|(exact(first,c)&exact(second,a)))


def question(net,st,p,act,method="joint"):
    result=options(net,st,p,method)
    return torch.where((act==ASK)[:,None,None],result,-1)


def test(net,w):
    n=len(w.truth)
    ids=torch.arange(n)
    origin=hear(net,w,net.observe(w.background),ids,"first")
    st,v,p=record(net,origin)
    before=fingerprint(numeric(st))
    attempts={a:question(net,st,p,v[:,0],a) for a in READS}
    assert before==fingerprint(numeric(st))
    prompt=attempts["joint"]
    valid=meaningful(prompt,w)
    # A valid spoken request requires two correct different names and
    # a displayable (internally consistent) pointer for each.
    # The full score also checks both picture columns and all pen actions.
    out=torch.full((n,len(EVENTS),12),-1,dtype=torch.long)
    second=torch.full_like(prompt,-1)
    def answer(state,i,key,signal,move=False):
        new,y,z=record(net,hear(net,w,state,i,signal,move))
        out[i,EVENTS.index(key)]=y
        return new,y,z

    if valid.any():
        rows=ids[valid]
        saved=select(st,rows)
        answer(recover(saved),rows,"left","left")
        answer(recover(saved),rows,"right","right")
        answer(think(recover(saved),19),rows,"moved","left",True)
        wait,again,pr=answer(recover(saved),rows,"repeated","repeat")
        second[rows]=question(net,wait,pr,again[:,0])
        both=meaningful(second,w)
        if both.any():
            assert not (both & ~valid).any()
            answer(select(wait,both[rows]),ids[both],"after","right",True)
    answer(recover(st),ids,"missing","absent")
    answer(recover(st),ids,"changed","replace")
    assert fingerprint(numeric(st))==before
    return dict(initial=v.tolist(),displays={a:u.tolist() for a,u in attempts.items()},
                second=second.tolist(),outcomes=out.tolist(),snapshot=before)


@torch.inference_mode()
def exam(tag):
    t0=int(time.time())
    nets={a:Settled(tag,a) for a in ARMS}
    proof=lambda:{a:checksum(m) for a,m in nets.items()}
    before=proof()
    panels=[]
    for salt in SALT:
        for k in DECKS:
            w=make(salt,k)
            data={a:test(m,w) for a,m in nets.items()}
            panels.append(dict(salt=salt,style=k,input=w.proof(),data=data))
            print(tag,k,salt,int(time.time())-t0,flush=True)
    assert proof()==before
    store(OUT/CODE/(tag+"_test.json"),dict(tag=tag,models=before,started=t0,
                                             ended=int(time.time()),panels=panels))


if __name__=="__main__":
    torch.set_num_threads(1)
    cmd=argparse.ArgumentParser()
    cmd.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    check()
    for t in cmd.parse_args().jobs:
        exam(t)
