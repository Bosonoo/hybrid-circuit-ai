"""Paired gaze tests. Frozen coefficients, one continuous state per visit."""
from pathlib import Path
import argparse
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from look_cell import ARMS,K,TRAVEL,CODE,OUT,TAGS,checksum,fingerprint
from look_world import SALTS,STYLES,N,generate,display,unseen
from look_fit import trained
from mep_fit import store


def proof(result):
    return fingerprint((*result[0],*result[1:]))


@torch.inference_mode()
def visit(net,arm,deck,salt,style):
    n=len(deck.start)
    paper=deck.paper.repeat(3,1,1)
    pos=deck.start.repeat(3,1)
    samples=deck.samples.transpose(0,1).reshape(3*n,16)
    actual=deck.targets.transpose(0,1).reshape(2*n,2)
    goals=torch.cat([actual,torch.full((n,2),-512.)])
    first_pos=pos.clone()
    st=net.show(net.initial(3*n),samples)
    # Swap only the 16 cue voltages between the two histories.
    flip=torch.cat((torch.arange(n,2*n),torch.arange(n),torch.arange(2*n,3*n)))
    exchanged=st._replace(cue=st.cue[flip])
    assert all(torch.equal(a[flip],b) for a,b in zip(st,exchanged,strict=True))
    entered=fingerprint(st)
    g=torch.Generator().manual_seed(293213+salt)
    viewed=[]
    picked=[]
    verified=[]
    deviations=[]
    move=[]
    repeated=swapped=""
    for t in range(K+TRAVEL):
        if t<K:
            frame=display(paper,pos)
            extra=None
            if arm=="random":
                extra=torch.rand(n,K,generator=g).repeat(3,1)
            if arm=="oracle":
                extra=goals
            response=net.step(st,frame,pos,arm,extra)
            if t==0 and arm=="all":
                alt=net.step(exchanged,frame,pos,arm)
                swapped=proof(alt)
                assert swapped==fingerprint(tuple(x[flip] for x in (*response[0],*response[1:])))
                assert fingerprint(st)==entered
            if t==3 and arm=="all":
                recovered=type(st)(*(z.clone() for z in st))
                repeated=proof(net.step(recovered,frame,pos,arm))
                assert repeated==proof(response)
            st,v,centre,available,accepted=response
            viewed.append(centre)
            picked.append(available)
            verified.append(accepted)
        else:
            st,v=net.coast(st,pos)
        pos=(pos+v).clamp(1.,126.)
        move.append(v.abs().sum(-1)>0)
        deviations.append((pos-goals).norm(dim=-1))
    gazes=torch.stack(viewed,1)
    used=torch.stack(picked,1)
    accept=torch.stack(verified,1)
    active=torch.stack(move,1)
    dist=torch.stack(deviations,1)
    assert accept.sum(1).max()<=1
    assert not (accept&~used).any()
    # A complete first view is centred on the correct marker. Subpixel
    # convention is top-left + 1.5, while the crop centre uses + 2.
    correct=(gazes-.5-goals[:,None]).norm(dim=-1)<1.
    first=(correct[:,0]&used[:,0]).int()
    ever=(correct&used).any(1).int()
    landing=(st.aim-goals).norm(dim=-1)
    unsafe=accept.any(1)&(landing>=1.)
    settled=(dist[:,-1]<1.)&~active[:,-5:].any(1)&~unsafe
    reached=(dist<1.).int().argmax(1)+1
    delay=torch.where((dist<1.).any(1),reached,K+TRAVEL+1)
    index=accept.int().argmax(-1)+1
    marked=torch.where(accept.any(-1),index,0)
    metrics=torch.stack([first,ever,marked,used.sum(1),active.any(1).int(),
                         unsafe.int(),settled.int(),delay],1)
    return dict(salt=salt,style=style,deck=fingerprint(deck),entry=entered,
                recovery=repeated,swap=swapped,final=fingerprint((*st,pos)),
                start=fingerprint((first_pos,)),visits=metrics.tolist(),
                looks=gazes[:,0].tolist(),stop=pos.tolist(),
                path=fingerprint((gazes,used,accept,active,dist)))


def examine(tag):
    for arm in ARMS:
        start=int(time.time())
        net=trained(tag,arm)
        digest=checksum(net)
        rows=[]
        for salt in SALTS:
            for style in STYLES:
                d=generate(salt,style)
                assert all(unseen(z) for z in (d.samples>.5).reshape(-1,16))
                rows.append(visit(net,arm,d,salt,style))
        assert checksum(net)==digest
        store(OUT/CODE/(tag+"_"+arm+"_test.json"),dict(tag=tag,arm=arm,started=start,model=digest,
            ended=int(time.time()),n=N,k=K,travel=TRAVEL,
            columns=["first","ever","accepted_at","looks","moved","wrong","settled","ticks"],rows=rows))
        print(tag,arm,int(time.time())-start,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for tag in p.parse_args().jobs:
        examine(tag)
