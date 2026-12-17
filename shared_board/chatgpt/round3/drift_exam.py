"""Compare five review policies from the identical numerical bookmark."""
from pathlib import Path
import argparse
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from drift_cell import Monitor,CODE,TAGS,OUT,ARMS,checksum,fingerprint
from drift_world import SALTS,STYLES,FORKS,COUNT,scene,display
from look_fit import trained as previous
from mep_fit import store

LIMIT=48


def trained(tag):
    base=previous(tag,"all")
    net=Monitor(tag[0])
    net.load_state_dict(base.state_dict(),strict=True)
    assert checksum(base)==checksum(net)
    return net.requires_grad_(False).eval()


def begin(net,d,style):
    pos=d.start.clone()
    st=net.show(net.initial(len(pos)),d.samples)
    for t in range(40 if style=="late" else 10):
        st,v,*_=net.advance(st,display(d.paper,pos),pos,"held")
        pos=(pos+v).clamp(1.,126.)
    return st,pos


def replicate(items,n):
    return type(items)(*(v.repeat(n,*([1]*(v.ndim-1))) for v in items))


def trial(net,scene_data,screens,shared,style,arm):
    n=len(scene_data.start)
    st=replicate(shared[0],len(FORKS))
    pos=shared[1].repeat(len(FORKS),1)
    first=scene_data.targets[:,0]
    actual=torch.cat((first,scene_data.targets[:,1],torch.full_like(first,-512.),
                      first+torch.tensor([4.,-4.])))
    old=first.repeat(len(FORKS),1)
    captured=[]
    visits=[]
    changes=[]
    moves=[]
    stale=[]
    distances=[]
    positions=[]
    starting=fingerprint((*st,pos))
    saved=None
    for tick in range(LIMIT):
        frame=display(screens.flatten(0,1),pos)
        sharp=style!="drop" or tick>=4
        if tick==2 and arm=="periodic":
            saved=type(st)(*(q.clone() for q in st))
        st,v,gaze,accepted,cleared,inspection=net.advance(st,frame,pos,arm,sharp)
        if tick==2 and arm=="periodic":
            retry=net.advance(saved,frame,pos,arm,sharp)
            assert fingerprint((*retry[0],*retry[1:]))==fingerprint((*st,v,gaze,accepted,cleared,inspection))
            saved=fingerprint(saved)
        pos=(pos+v).clamp(1.,126.)
        cost=(gaze[:,0]>-128.)
        if not sharp:
            assert not cost.any()
        turns=v.norm(dim=-1)
        captured.append(accepted)
        visits.append(torch.stack((cost.int(),inspection.int()),1))
        changes.append(cleared)
        moves.append(turns)
        stale.append(turns*((st.aim-old).norm(dim=-1)<1.))
        distances.append((pos-actual).norm(dim=-1))
        positions.append(pos)
    movement=torch.stack(moves,1)
    distance=torch.stack(distances,1)
    devalued=torch.stack(changes,1)
    findings=torch.stack(captured,1)
    views=torch.stack(visits,1)
    end=(distance[:,-1]<1.)&~(movement[:,-5:]>0.).any(1)
    arrived=torch.where((distance<1.).any(1),(distance<1.).int().argmax(1)+1,LIMIT+1)
    cut=torch.where(devalued.any(1),devalued.int().argmax(1)+1,LIMIT+1)
    travel=torch.stack(stale,1).sum(-1)
    return dict(arm=arm,start=starting,finish=fingerprint((*st,pos)),
                proof=fingerprint((distance,movement,devalued,findings,views,torch.stack(positions,1))),
                replay=saved,end=pos.tolist(),rows=torch.stack((end.int(),arrived,cut,
                    views[:,:,0].sum(1),views[:,:,1].sum(1),findings.int().sum(1),
                    movement.sum(1),travel),1).tolist())


@torch.inference_mode()
def examine(tag):
    net=trained(tag)
    t=int(time.time())
    digest=checksum(net)
    rows=[]
    for salt in SALTS:
        for k in STYLES:
            d,images=scene(salt,k)
            shared=begin(net,d,k)
            start=fingerprint((*shared[0],shared[1]))
            panels=[trial(net,d,images,shared,k,a) for a in ARMS]
            assert fingerprint((*shared[0],shared[1]))==start
            active=((shared[0].aim-d.targets[:,0]).norm(dim=-1)<1.)&(shared[0].confidence>=.4)
            rows.append(dict(salt=salt,style=k,entry=start,aligned=active.int().tolist(),
                  position=shared[1].tolist(),deck=fingerprint((*d,images)),panels=panels,
                  state=sum(a[0].numel()*a.element_size() for a in shared[0])))
            print(tag,k,salt,int(time.time())-t,flush=True)
    assert checksum(net)==digest
    store(OUT/CODE/(tag+"_test.json"),dict(tag=tag,model=digest,started=t,ended=int(time.time()),
          n=COUNT,ticks=LIMIT,forks=list(FORKS),columns=["settled","arrive","cancel","views",
              "confirmations","new_aims","travel","old_travel"],rows=rows))


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for job in p.parse_args().jobs:
        examine(job)
