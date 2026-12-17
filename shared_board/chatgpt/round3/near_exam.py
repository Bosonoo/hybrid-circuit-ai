"""R3DRIFTR. Four matched conditions on exactly the same bookmarks."""
from pathlib import Path
import argparse
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from near_cell import Local,trained,TAGS,MODES,CODE,OUT,checksum,fingerprint
from near_world import COUNT,STYLES,SALTS,FORKS,scene,display,panels,goals
from drift_exam import replicate
from mep_fit import store

LIMIT=48


def history(net,d):
    # Keep reviews running before intervention. Sample four distinct
    # clock phases. No intervention signal is fed to the controller.
    n=len(d.start)
    pos=d.start.clone()
    st=net.show(net.initial(n),d.samples)
    stop=40+torch.arange(n)%4
    for t in range(43):
        after,v,*_=net.advance(st,display(d.paper,pos),pos,"periodic")
        def mix(a,b):
            return torch.where((t<stop).view(n,*([1]*(a.ndim-1))),a,b)
        st=type(st)(*(mix(a,b) for a,b in zip(after,st,strict=True)))
        pos=mix((pos+v).clamp(1.,126.),pos)
    return st,pos


def trial(net,d,images,shared):
    st=replicate(shared[0],len(FORKS))
    pos=shared[1].repeat(len(FORKS),1)
    paper=images.flatten(0,1)
    actual=goals(d).flatten(0,1)
    positions=[]
    moves=[]
    cuts=[]
    choices=[]
    observations=[]
    entry=fingerprint((*st,pos))
    for tick in range(LIMIT):
        frame=paper if net.mode=="separate" else display(paper,pos)
        st,v,gaze,accepted,lost,review=net.advance(st,frame,pos,"periodic")
        pos=(pos+v).clamp(1.,126.)
        positions.append(pos)
        moves.append(v.norm(dim=-1))
        choices.append(accepted)
        cuts.append(lost)
        observations.append(gaze[:,0]>-128)
    travel=torch.stack(moves,1)
    accepted=torch.stack(choices,1)
    displaced=torch.stack(cuts,1)
    rays=torch.stack(observations,1)
    trajectory=torch.stack(positions,1)
    distance=(trajectory-actual[:,None]).norm(dim=-1)
    settled=(distance[:,-1]<1.)&~(travel[:,-5:]>0.).any(-1)
    end=(distance[:,-1]<1.)
    cut=torch.where(displaced.any(1),displaced.int().argmax(1)+1,LIMIT+1)
    rows=torch.stack((settled.int(),cut,accepted.sum(1),travel.sum(1),rays.sum(1),end.int()),1)
    return dict(arm=net.mode,start=entry,finish=fingerprint((*st,pos)),end=pos.tolist(),
                proof=fingerprint((trajectory,travel,accepted,displaced,rays)),rows=rows.tolist())


@torch.inference_mode()
def examine(tag):
    start=int(time.time())
    modes={k:trained(tag,k) for k in MODES}
    original=checksum(modes["prior"])
    frames=[]
    for s in SALTS:
        for k in STYLES:
            d,images=scene(s,k,COUNT)
            shared=history(modes["prior"],d)
            before=fingerprint((*shared[0],shared[1]))
            screens=panels(d,images,shared[1])
            result=[trial(net,d,screens,shared) for net in modes.values()]
            assert fingerprint((*shared[0],shared[1]))==before
            frames.append(dict(salt=s,style=k,start=before,hand=shared[1].tolist(),phase=shared[0].age.tolist(),
                    deck=fingerprint((*d,screens)),results=result))
            print(tag,k,s,int(time.time())-start,flush=True)
    assert all(checksum(net)==original for net in modes.values())
    store(OUT/CODE/(tag+"_test.json"),dict(tag=tag,started=start,ended=int(time.time()),
            forks=list(FORKS),n=COUNT,horizon=LIMIT,model=original,
            columns=["settled","cut","acquired","travel","looks","arrived"],frames=frames))


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for t in p.parse_args().jobs:
        examine(t)
