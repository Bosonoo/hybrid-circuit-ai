"""Rank and validate duplicate ink marks. No address enters a locator."""
from pathlib import Path
import argparse
import hashlib
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F
import assembly
import checkpoint as ck
import contract as io
from focal import Focal
from focal_probe import CONDITIONS
from pane_field import WIDTH,HEIGHT,THRESHOLD,PEAKS
import pane_world as w
from phase_probe import native
import phase_field as ph
from read_reply import conversation
import sites
from trainer import now


COUNT=32
BASE=16731949
BATCH=8
NAMES=("large","small","scale","long")
VARIANTS=("single","duplicate","neighbours")


def same_half(scene,start,seed,side):
    # Separate rectangles inside the same half. Do not require a centre seam.
    g=torch.Generator().manual_seed(seed+271)
    right=(start[:,0]>=WIDTH//2).long()
    upper=start[:,1]+side<=HEIGHT//2
    other=torch.stack((right*(WIDTH//2)+torch.randint(WIDTH//2-side+1,(len(start),),generator=g),
           torch.where(upper,HEIGHT-side,0)),1)
    # A tall tile crossing the midline may overlap the top, choose the
    # other vertical edge in that case. Distance is at least one side.
    other[:,1]=torch.where(start[:,1]<side,HEIGHT-side,other[:,1])
    assert ((other[:,1]-start[:,1]).abs()>=side).all()
    active=torch.ones_like(scene.focus)
    return scene._replace(extra=w.compose(scene.walls,other,active,side))


def both(scene,xy,mode):
    if mode=="single":
        return [xy]
    idx=scene.extra[:,0]
    return [xy,torch.stack((idx%WIDTH,idx//WIDTH),1)]


def shortlist(v,foot,n):
    if n==PEAKS:
        return ph.local_candidates(v,foot)
    peak=F.max_pool2d(v,foot,1,foot//2)
    winners=v.masked_fill(v<peak,-1.).flatten(1).topk(n,1).indices
    return 2*torch.stack((winners%v.size(-1),winners//v.size(-1)),-1)


def estimate(light,marker):
    overview=F.avg_pool2d(light,2)
    votes={tag:[] for tag in NAMES}
    log={}
    for k in (16,20,24):
        glyph,v=sites.response(overview,marker,k)
        log[k]=dict(image=v)
        for tag,foot,n in (("large",9,8),("small",3,8),("long",3,16)):
            points=shortlist(v,foot,n)
            log[k][tag]=points
            proposal=sites.contacts(light,glyph,points)
            votes[tag].append(proposal)
            if n==8 and foot==sites.width(k):
                votes["scale"].append(proposal)
    return {t:ph.choice(block) for t,block in votes.items()},log


def audit(v,dest,k):
    target=dest+dest.new_tensor([k,0])
    image=v["image"][:,0]
    delta=torch.arange(3)
    z=target[:,None]+torch.stack((delta.repeat(3)-1,delta.repeat_interleave(3)-1),1)
    x,y=z.unbind(2)
    okay=(x%2==0)&(y%2==0)&(x>=0)&(y>=0)&(x//2<image.size(2))&(y//2<image.size(1))
    j=torch.arange(len(z))[:,None]
    x=(x//2).clamp(0,image.size(2)-1)
    y=(y//2).clamp(0,image.size(1)-1)
    near=image[j,y,x].masked_fill(~okay,-1.)
    best=near.max(1).values
    result=dict(native_coarse=best)
    for tag,foot in (("large",9),("small",3)):
        peaks=F.max_pool2d(image[:,None],foot,1,foot//2)[:,0]
        value=near.masked_fill(near<peaks[j,y,x],-1.).amax(1)
        winners=image.masked_fill(image<peaks,-1.)
        rank=(winners>value[:,None,None]).sum((1,2))+1
        offset=(v[tag]-target[:,None]).abs().amax(2)
        result[tag+"_rank"]=torch.where(value>=0,rank,0)
        result[tag+"_spent"]=(offset<=8).sum(1)
        result[tag+"_survived"]=(offset<=1).any(1)
    return [{t:a[i].item() for t,a in result.items()} for i in range(len(target))]


def section(net,pad,seed,origin,k,method,mode,count,turn,calibration):
    lifted=mode!="single"
    examples=[]
    h=hashlib.sha256()
    requests=conversation(count)[turn][0]
    for base in range(0,count,BATCH):
        q=requests[base:base+BATCH]
        page=pad.image(q,origin+base)
        scene,xy=w.board(page,origin+base,"duplicate" if lifted else "single",8*k)
        if mode=="neighbours":
            scene=same_half(scene,xy,origin+base,8*k)
        body=io.rest(torch.tensor([[76.,124.]]).repeat(BATCH,1))
        light=w.reveal(scene.frame,scene,body,method).mean(1,keepdim=True)
        h.update(light.numpy().tobytes())
        chosen,log=estimate(light,net.marker)
        if base==0 and calibration:
            assert ck.differences(chosen["scale"],sites.find(light,net.marker))==0.
            assert ck.differences(chosen["small"],net.locate(light))==0.
        # Until here neither policy nor competing arm saw the answers.
        positions=both(scene,xy,mode)
        diagnostic=[audit(log[k],p,k) for p in positions]
        native_score=[native(light,p,k,net.marker) for p in positions]
        for i in range(BATCH):
            marks=[]
            for pos,d,s in zip(positions,diagnostic,native_score,strict=True):
                marks.append(dict(x=int(pos[i,0]),y=int(pos[i,1]),evidence=float(s[i]),**d[i]))
            output={}
            for name,rows in chosen.items():
                x,y,size,winner,rival,found=rows[i].tolist()
                passed=not found if lifted else bool(found and size==k and [x,y]==xy[i].tolist())
                output[name]=dict(x=x,y=y,k=size,winner=winner,rival=rival,
                         found=bool(found),correct=passed)
            examples.append(dict(index=base+i,marks=marks,output=output))
    return examples,h.hexdigest()


def stats(rows):
    out=dict(n=len(rows))
    out["readable"]=sum(all(m["evidence"]>=THRESHOLD for m in r["marks"]) for r in rows)
    for name in NAMES:
        out[name]=sum(r["output"][name]["correct"] for r in rows)
    for name in ("small","large"):
        failures=[r for r in rows if not r["output"][name]["correct"]]
        unseen=[m for r in failures for m in r["marks"] if not m[name+"_survived"]]
        out[name+"_masked"]=sum(m[name+"_rank"]==0 for m in unseen)
        out[name+"_crowded"]=sum(m[name+"_rank"]>0 for m in unseen)
        out[name+"_retained"]=sum(all(m[name+"_survived"] for m in r["marks"]) for r in failures)
    return out


@torch.no_grad()
def run(args):
    net,d=assembly.load(args.checkpoint,"cpu")
    assert type(net) is Focal
    folder=ck.private(args.name)
    folder.mkdir(exist_ok=False)
    seed=net.core.seed
    plan=[(w.CHECK+t*1009,k,"nearest","duplicate",8,t,True)
          for k in (16,20) for t in range(3)]
    fresh=[(k,m,kind) for k,m in CONDITIONS for kind in VARIANTS]
    plan+=[(BASE+seed+1009*j,k,m,kind,COUNT,0,False) for j,(k,m,kind) in enumerate(fresh)]
    ck.record(folder/"settings.json",dict(at=now(),seed=seed,checkpoint=args.checkpoint,plan=plan,
              stage=d["config"]["stage"],batch=BATCH,sources=ck.source(),usd=0,os_input=False,device="cpu"))
    summary=[]
    for j,(origin,k,m,kind,n,t,old) in enumerate(plan):
        pad=w.Owner("cpu",m)
        rows,digest=section(net,pad,seed,origin,k,m,kind,n,t,old)
        s=stats(rows)
        need=n*.98 if kind=="single" else n
        head=dict(origin=origin,k=k,method=m,mode=kind,seed=seed,index=j,
                  original=old,turn=t,digest=digest,**s,passed=s["scale"]>=need)
        summary.append(head)
        ck.record(folder/f"ranks_{j}.json",dict(**head,rows=rows))
        print(seed,j,k,m,kind,[s[k] for k in NAMES],s["readable"],flush=True)
    ck.record(folder/"site_study.json",dict(seed=seed,summary=summary,passed=all(v["passed"] for v in summary)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
