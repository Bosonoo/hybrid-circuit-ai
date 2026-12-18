"""Offline optical and trajectory diagnosis for the exact WITNESS test cells."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from alias_run import proof
import assembly
import checkpoint as ck
from desk import rough,responsive
from ground import adapted,effect
from paint_proof import sample
from trainer import now
import two_school as school
from two_paint import lamp,surround
from visit_full import fp


def aperture(pixels,enabled):
    r=pixels.clone()
    r[:,:,2:16,80:100]=torch.where(enabled[:,:,None,None],pixels[:,:,:1,80:81],
                                  pixels[:,:,2:16,80:100])
    return r


def estimate(net,p,expected):
    seen,match=lamp(p,expected)
    original=surround(p,seen)
    front=sample(p,expected)[0]
    quiet=aperture(p,seen)
    both=torch.where(front[:,:,None,None],original,quiet)
    def read(view):
        return responsive(net.surroundings(rough(adapted(view,effect(view,expected),net.paper))))[:,2]
    return torch.stack((read(original),read(both),seen[:,0].float(),match[:,0].float()),1)


def well_pixels(board,rows,xy,stamp):
    p=board.frames[rows,2].float()/255.
    target=board.paint[rows,stamp].float()/255.
    p[:,:,2:16,80:100]=target[:,:,None,None]
    p[:,:,2:4,80:100]=240./255.
    p[:,:,14:16,80:100]=16./255.
    x,y=xy.round().long().unbind(1)
    j=torch.arange(9)
    loc=x[:,None]+128*y[:,None]+j%3-1+128*(j//3-1)
    p.flatten(2).scatter_(2,loc[:,None].expand(-1,3,-1),.98)
    return p,target


def inspect(net,tag,origin):
    saved=json.loads((ck.private(tag)/f"two_{origin}.json").read_bytes())
    h=school.panel(origin,32)
    board=school.world(origin,h,"base","cpu")
    assert saved["frames"]==proof(board.frames)
    choices=[]
    taps=[]
    for ex in saved["examples"]:
        i=ex["id"]
        row=saved["rows"][i]
        if not row["legal"]:
            continue
        xy=np.array(ex["xy"])
        drive=np.asarray(ex["light"])
        window=np.array(ex["windows"])
        selected=np.array(ex["side"])
        failed=row["first"] in ("primary_find","primary_no_press")
        if failed:
            times=np.arange(len(window)-12,len(window))
            assert (window[times]==2).all() and not selected[times-1].any()
            ids=torch.full((len(times),),i)
            stamp=torch.nonzero(board.identity[i,2]==row["goal"][1])[0,0].expand_as(ids)
            light,target=well_pixels(board,ids,torch.from_numpy(xy[times-1]),stamp)
            z=estimate(net,light,target).numpy()
            recorded=drive[times,4]
            gap=float(np.abs(recorded-z[:,0]).max())
            choices.append(dict(id=i,origin=origin,seed=net.core.seed,failure=row["first"],
                       goal=row["goal"],frames=len(times),recorded=float(recorded.mean()),
                       recomputed=float(z[:,0].mean()),conditional=float(z[:,1].mean()),
                       lowest=float(z[:,1].min()),seen=int(z[:,2].sum()),agrees=int(z[:,3].sum()),
                       gap=gap,explained=bool(gap<.001 and z[:,1].min()>.9)))
        speed=np.linalg.norm(np.diff(xy,axis=0,prepend=xy[:1]),axis=1)
        for k,d in enumerate(row["ink"]["strokes"]):
            at=d["down"]
            if at is None:
                continue
            prior=speed[at-2:at]
            earliest=next((t for t in range(5) if speed[at+t-2:at+t].max()<=.30),None)
            taps.append(dict(seed=net.core.seed,id=i,origin=origin,stroke=k+1,at=at,
                   early=not d["stable"],before2=round(float(prior[0]),5),
                   before1=round(float(prior[1]),5),compatible=bool(prior.max()<=.30),
                   wait=earliest,dist=round(d["start_error"],6)))
    return choices,taps


def supports(net,seed):
    # Same well foreground on all screens, with and without alternate
    # filtering. The counterfactual backgrounds are deliberately artificial.
    n=128
    rng=np.random.default_rng(school.TRAIN+seed)
    mix=np.stack([rng.permutation(10)[:4] for _ in range(n)])
    desk=school.ui.screens(school.TRAIN+seed,mix,"base")
    rows=torch.arange(n)
    slot=torch.tensor(rng.integers(0,4,n))
    xy=desk.locations[rows,2,slot].float()
    controls=[]
    for view in range(4):
        varied=desk.frames.clone()
        varied[:,2]=desk.frames[:,view]
        q=desk._replace(frames=varied)
        p,target=well_pixels(q,rows,xy,slot)
        data=estimate(net,p,target)
        controls.append(dict(seed=seed,view=view,true_palette=view==2,n=n,
              before=int((data[:,0]>.9).sum()),after=int((data[:,1]>.9).sum()),
              old_false=int((data[:,0]>.5).sum()) if view!=2 else 0,
              new_false=int((data[:,1]>.5).sum()) if view!=2 else 0))
    return controls


@torch.no_grad()
def audit(name):
    root=ck.private(name)
    root.mkdir(exist_ok=False)
    choices=[]
    taps=[]
    samples=[]
    origins=[]
    for i in (1,2,3):
        tag="v2witnessbase"+str(i)
        cfg=json.loads((ck.private(tag)/"settings.json").read_bytes())
        pt=cfg["checkpoint"]
        assert fp(pt)==cfg["digest"]
        net,_=assembly.load(pt,"cpu")
        for origin in school.DEV:
            a,b=inspect(net,tag,origin)
            choices+=a
            taps+=b
            origins.append(dict(run=tag,origin=origin))
        samples+=supports(net,i)
    ck.record(root/"pairs.json",dict(choices=choices,taps=taps,samples=samples,origins=origins,
                 sources=ck.source(),os_input=False,usd=0,at=now()))
    for row in choices:
        print(row,flush=True)
    print("early",[(x["seed"],x["stroke"],x["wait"]) for x in taps if x["early"]])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    audit(p.parse_args().name)
