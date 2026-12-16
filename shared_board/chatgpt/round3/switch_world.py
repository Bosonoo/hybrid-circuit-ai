"""R3SWITCH. A final pointer is the only measured outcome in branch practice."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from switch_cell import Packet,think,force
from overlap_world import TEXT,Dialogue,Cards,unique,sample,fingerprint

REPEATS=100
# Only the deliberately privileged controls and the standalone diagnostic
# are allowed to look up the correct action. No text table in the listener.
CLAMPS=dict(show=0,begin=1,change=1,single=1,join=2,go=3,back=4,plus=5,other=6,ignore=7)
# Independent exercise key. In one-name examples start looking at card 1,
# then either keep it, replace it with 0 or be unable to choose between them.
# In two-name examples follow the source after the new sentence. It already
# points at 1. The free name is first in one case and last in the twin.
# In both, the other name refers to 0. Ambiguous displays require refusal.
DESIRED=dict(show=(1,),begin=(0,),single=(0,),change=(0,),join=(3,),
             go=(0,1),back=(1,0),plus=(3,1),other=(1,3),ignore=(1,1))


def catalogue(n):
    return [(key,i,q) for key,group in TEXT.items()
            for i,q in enumerate(group) if q.count("{}")==n]


def group(seed,n,dev,total=REPEATS):
    book=Dialogue("cpu",False,TEXT)
    source=Cards("cpu",191099+seed,False)
    r=np.random.default_rng(606365+seed+100*n)
    rows=catalogue(n)
    batch=total*len(rows)
    base=sample(r,batch,4,book.n)
    side=np.arange(batch)//total
    offset=np.array([book.ranges[k][0]+i*book.n**n for k,i,q in rows])[side]
    choice=np.array([CLAMPS[key] for key,i,q in rows])[side]
    want=np.array([DESIRED[key] for key,i,q in rows])[side]
    pick=r.integers(0,3,batch) if n==1 else r.integers(3,8,batch)
    percentage=r.permutation(batch)  # random selection, no stratification by word
    where=r.random((batch,3)).argsort(-1)
    shown=book.code(r,"show",base[np.arange(batch)[:,None],where])
    a,b,_,v=base.T
    if n==1:
        prefix=book.code(r,"single",b)
        queries=(offset+a,)
        after=()
    else:
        prefix=book.code(r,"go",v,b)
        queries=(offset+v*book.n+a,offset+a*book.n+v)
        after=(book.code(r,"single",v),)
    lessons=np.column_stack((shown,prefix))
    length=5+int(n==2)
    dot=torch.full((batch,length),-1,dtype=torch.long)
    dot[:,:3]=torch.from_numpy(where)
    designs=source.world.motifs[unique(r,len(source.world.motifs),batch)]
    frames,index=source.draw(designs,dot)
    expected=torch.from_numpy(want)
    target=torch.where(expected==3,3,index[:,-1].gather(1,expected.clamp_max(2)))
    def packet(messages,t):
        if messages.ndim==1:
            messages=messages[:,None]
        return Packet(book.end[messages],book.letters[messages],frames[:,t:t+messages.shape[1]])
    history=packet(lessons,0)
    questions=[packet(x,4) for x in queries]
    later=[packet(x,5) for x in after]
    truth,select,order=[torch.from_numpy(q) for q in (choice,pick,percentage)]
    proof=fingerprint((*history,*(u for q in (*questions,*later) for u in q),target,select,order))
    return dict(history=history,questions=questions,later=later,target=target,truth=truth,
                chosen=select,order=order,rows=rows,proof=proof,dev=dev,n=n,total=total)


def snapshot(st):
    return fingerprint((*st.sensory,*st[1:]))


def collect(net,d,width=96):
    branches=range(3) if d["n"]==1 else range(3,8)
    decisions=[]
    checks=[]
    for j in range(0,len(d["truth"]),width):
        def use(p):
            return Packet(*(x[j:j+width].to(d["dev"]) for x in p))
        state=net.observe(use(d["history"]))
        # No transcript replay. Every outcome starts with this exact state.
        before=snapshot(state)
        probes=[]
        for q in d["questions"]:
            one=use(q)
            result=[]
            for k in branches:
                effect=torch.full((len(one.tail),),k,device=d["dev"])
                after=force(net,state,one,effect)
                if d["later"]:
                    after=net.observe(use(d["later"][0]),after)
                action=net.output(think(after,8)).point.argmax(-1)
                result.append(action)
            probes.append(torch.stack(result,1))
        assert before==snapshot(state)
        checks.append(before)
        decisions.append(torch.stack(probes,-1).cpu())
    return torch.cat(decisions),checks
