"""Practice a single coefficient against synthetic uncluttered light."""
from dataclasses import replace,asdict
from pathlib import Path
import argparse
import sys
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from desk import rough,responsive
from fit_desk import windows
from fit_paperlight import clutter
from ground import Easel,Ground,Studio40,Hush,adapted,effect
import contract as io
import mini_windows as ui
from trainer import now
from visit_full import fp,write

GROUPS=(8,24,48)


def summary(net,fields):
    y=responsive(net.surroundings(fields))
    return dict(n=len(y),full=int((y[:,3]>=.99999).sum()),mean=float(y[:,3].mean()),
         minimum=float(y[:,3].min()),intrusion=int((y[:,:3].amax(1)>0.).sum()))


def train(net,seed):
    views,board,filters=windows(seed)
    assert torch.equal(filters,net.filters)
    blank=views[:,ui.SHEET]
    goal=board.paint[:,0].float()/255.
    numerator=0.
    divisor=0.
    fields=[]
    for j in GROUPS:
        raw=clutter(views,board,seed,j)
        shift=effect(raw,goal)
        y=blank[:,1]-raw[:,1]
        numerator+=float((y.double()*shift).sum())
        divisor+=float(shift.double().square().sum())
        fields.append((raw,shift))
    assert divisor>0.
    scale=max(0.,min(1.,numerator/divisor))
    net.paper.fill_(scale)
    prior=[]
    after=[]
    error=[]
    for raw,shift in fields:
        q=adapted(raw,shift,net.paper)
        prior.append(rough(raw))
        after.append(rough(q))
        error.append((float((raw[:,1]-blank[:,1]).square().mean()),
                      float((q[:,1]-blank[:,1]).square().mean())))
    # No physical action is measured in this fit. Check that the
    # added current is zero on every practice view without a receipt.
    extra=views[:,torch.arange(6)!=ui.SHEET].flatten(0,1)
    max_change=0.
    for sample in extra.split(32):
        d=effect(sample,goal[:1].expand(len(sample),-1))
        max_change=max(float(d.abs().max()),max_change)
    return dict(before=summary(net,torch.cat(prior)),after=summary(net,torch.cat(after)),
        scale=scale,unnormalised=numerator/divisor,groups=GROUPS,pages=len(extra),change=max_change,
        mse=error,privileged=True)


@torch.no_grad()
def fit(a):
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is (Studio40 if a.transfer else Hush)
    src=ck.source()
    for mod in ("house","assent","chipview","desk","rearm","content","twin","alias_memory",
                "duet","fit_desk","fit_paperlight","mini_windows","contract","paint_proof"):
        assert d["sources"][mod+".py"]==src[mod+".py"],mod
    proof="temporal" if a.transfer else "chip"
    base=json.loads((ck.locate(a.checkpoint).parent/(proof+".json")).read_bytes())
    assert base["verified"] and base["sha256"]==fp(a.checkpoint)
    seed=parent.core.seed
    cls=Easel if a.transfer else Ground
    stage="rehearse_easel" if a.transfer else "rehearse_ground"
    cfg=replace(io.Config(**d["config"]),stage=stage)
    net=cls(seed).eval()
    miss,extra=net.load_state_dict(parent.state_dict(),strict=False)
    assert miss==["paper"] and not extra
    net.core.refresh()
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    info=dict(seed=seed,stage=stage,parent=a.checkpoint,digest=fp(a.checkpoint),
              solves=int(not a.transfer),updates=0,device="cpu",usd=0,os_input=False,
              transfer=a.transfer,origin=ui.TRAIN+seed)
    ck.record(root/"settings.json",dict(**info,at=now(),config=asdict(cfg),sources=src))
    if a.transfer:
        alt,z=assembly.load(a.transfer,"cpu")
        assert type(alt) is Ground and alt.core.seed==seed
        fit=json.loads((ck.locate(a.transfer).parent/"ground.json").read_bytes())
        assert fit["verified"] and fit["sha256"]==fp(a.transfer)
        assert set(z["model"])-set(d["model"])=={"paper"}
        assert set(d["model"])-set(z["model"])=={"persistence"}
        for k in set(z["model"])&set(d["model"]):
            assert torch.equal(z["model"][k],d["model"][k]),k
        net.paper.copy_(alt.paper)
        report=dict(scale=float(net.paper[0]),from_sha=fp(a.transfer))
    else:
        report=train(net,seed)
    record=dict(d,stamp=cfg.stamp(),config=asdict(cfg),sources=src,model=net.state_dict(),traces=info)
    pt=write(root,"u000250",record)
    restored,z=assembly.load(pt,"cpu")
    assert type(restored) is cls
    for k in ("model","ctx","optimizer","scheduler","random","stream_position","scene"):
        assert ck.differences(record[k],z[k])==0.,k
    for k,v in d["model"].items():
        assert torch.equal(v,z["model"][k]),k
    ck.record(root/"ground.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
              dimensions=restored.dimensions(restored.initial(1)),practice=report))
    print(pt,report,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--name",required=True)
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--transfer")
    fit(parser.parse_args())
