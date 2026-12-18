"""Optical intervention arms. Only artificial training screens and labels."""
from pathlib import Path
from dataclasses import asdict,replace
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
import contract as io
from desk import rough,responsive
from fit_desk import windows
from fit_draft import solve
import mini_windows as ui
from paperlight import isolated
from rearm import Cross
from trainer import now
from visit_full import fp,write


def clutter(views,board,seed,density):
    # A deliberately non-semantic distribution of sparse lines, regions
    # and a pointer. The active colour and cursor position are unrelated
    # to where either will be at test time.
    g=torch.Generator().manual_seed(seed+14300000+density)
    sheet=views[:,ui.SHEET].clone()
    n=len(sheet)
    q=torch.arange(128).view(1,1,-1)
    y=q.transpose(1,2)
    for _ in range(density):
        start=torch.randint(11,107,(n,1,1),generator=g)
        level=torch.randint(26,107,(n,1,1),generator=g)
        length=torch.randint(5,32,(n,1,1),generator=g)
        slope=torch.rand(n,1,1,generator=g)*2.-1.
        mark=((y-level-slope*(q-start)).abs()<=.8)&(q>=start)&(q<start+length)
        sheet=torch.where(mark[:,None],board.paint[:,0,:,None,None].float()/255.,sheet)
    p=torch.randint(2,126,(n,2,1,1),generator=g)
    covered=((q-p[:,0]).abs()<=1)&((y-p[:,1]).abs()<=1)
    held=(torch.rand(n,1,1,1,generator=g)>.5)
    return torch.where(covered[:,None],torch.where(held,.65,.98),sheet)


def optical(net,seed,refit):
    views,board,filters=windows(seed)
    assert torch.equal(filters,net.filters)
    n=len(views)
    base=rough(views.flatten(0,1))
    screens=[clutter(views,board,seed,i) for i in (2,16)]
    x=torch.cat([base]+[rough(q) for q in screens])
    blank=torch.eye(6)[ui.SHEET].repeat(n)
    y=torch.cat((blank,torch.ones(n*2)))[:,None]
    def summary():
        a=responsive(net.surroundings(x))
        return dict(full=int((a[:,3]>=1.-1.e-5).sum()),positive=int(y.sum()),
               false=int(((a[:,3]>.0)&(y[:,0]==0.)).sum()),
               intrusion=int(((a[:,:3].amax(1)>0.)&(y[:,0]>0.)).sum()),
               min_drive=float(a[y[:,0]>0.,3].min()))
    before=summary()
    if refit:
        net.surroundings.weight[3:].copy_(solve(x,y))
    after=summary()
    # Privileged pre-motor diagnostic over every practice colour, including
    # absent wells. Detection here uses the calibrated RGB directly.
    images=views[:,ui.WELLS]
    sums=[]
    grid=torch.arange(128)
    for goal in range(10):
        pigment=torch.from_numpy(ui.colour.SWATCH[goal]).float().repeat(n,1)/255.
        response=net.compare(pigment,images)
        positions=board.locations[:,ui.WELLS]
        xx,yy=positions.unbind(2)
        inside=((grid[None,None,None,:]-xx[:,:,None,None]).abs()<=3)&(
                (grid[None,None,:,None]-yy[:,:,None,None]).abs()<=3)
        expected=(inside&(board.identity[:,ui.WELLS]==goal)[:,:,None,None]).any(1)
        def rates(value):
            return dict(hit=int(((value>.5)&expected).sum()),on=int(expected.sum()),
                  outside=float(value.masked_fill(expected,0.).sum()),
                  leak=int((value.masked_fill(expected,0.).sum((1,2))>1.).sum()))
        sums.append(dict(goal=goal,old=rates(response),new=rates(isolated(response))))
    return dict(screens=n*6,augmented=n*2,before=before,after=after,ideal=sums)


@torch.no_grad()
def fit(a):
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Cross
    src=ck.source()
    for k in ("desk","rearm","mini_windows","fit_desk","fit_draft","duet","content",
              "fine","paint_proof","contract","desk_test","desk_grade","desk_ui"):
        assert src[k+".py"]==d["sources"][k+".py"],k
    base=json.loads((ck.locate(a.checkpoint).parent/"rearm.json").read_bytes())
    assert base["verified"] and fp(a.checkpoint)==base["sha256"]
    seed=parent.core.seed
    stage="rehearse_"+a.arm
    cls=assembly.architecture(stage)
    cfg=replace(io.Config(**d["config"]),stage=stage)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    model=cls(seed).eval()
    model.load_state_dict(parent.state_dict())
    model.core.refresh()
    refit=a.arm in ("paperlight","studio")
    info=dict(seed=seed,parent=a.checkpoint,digest=fp(a.checkpoint),device="cpu",arm=a.arm,
              solves=int(refit),updates=0,os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=src,config=asdict(cfg)))
    scores=optical(model,seed,refit)
    for k,v in parent.state_dict().items():
        new=model.state_dict()[k]
        if k=="surroundings.weight" and refit:
            assert torch.equal(v[:3],new[:3]) and not torch.equal(v[3],new[3])
        else:
            assert torch.equal(v,new),k
    obj=dict(d,model=model.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000250",obj)
    restored,saved=assembly.load(pt,"cpu")
    assert type(restored) is cls
    assert ck.differences(model.state_dict(),restored.state_dict())==0.
    for k in ("ctx","scene","stream_position","optimizer","scheduler","random"):
        assert ck.differences(saved[k],d[k])==0.,k
    ck.record(folder/"illumination.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
              dimensions=restored.dimensions(restored.initial(1)),practice=scores))
    print(pt,scores["before"],scores["after"],[(k["goal"],k["old"]["leak"],k["new"]["leak"])
         for k in scores["ideal"] if k["new"]["leak"]+k["old"]["leak"]],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    cli.add_argument("--arm",required=True,choices=("paperlight","bounded","studio"))
    fit(cli.parse_args())
