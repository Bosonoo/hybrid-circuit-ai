"""Verify the shared trunk, then put the additional connections on ROUNDTRIP."""
import argparse
from dataclasses import asdict,replace
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
import contract as io
from fit_mature import parent_check
from join_union import neutral,compare_inheritance
from postmark import Postmark
import recall_test as r
import release
from round_trip import RoundTrip
import trail_memory as z
import thread_memory as t
from trainer import now
from visit_full import fp,write


EXTRA=("core.code","core.ending","core.onset.weight","core.onset.bias")


def neutral_gap(old,child):
    before=old.initial(2)
    added=child.initial(2)
    changes=[]
    for _ in range(2):
        obs=neutral(before)
        x,before,a=old.tick(obs,before)
        y,added,b=child.tick(obs,added)
        st=added.charges
        assert not st.lkey[:,t.PREVIOUS:].any()
        without=added._replace(charges=st._replace(lkey=st.lkey[:,:t.PREVIOUS]))
        changes.append(ck.differences((x,before,a),(y,without,b)))
    return changes


def path_gap(source,child):
    old=source.initial(1)
    current=child.initial(1)
    out=[]
    maximum=0.
    for prompt in ["Hello.","My dog's name is Max.","No, my dog is called Ted.",r.QUESTION]:
        old,x=r.turn(source,old,prompt)
        current,y=r.turn(child,current,prompt)
        maximum=max(maximum,ck.differences(old,current))
        assert x==y
        out.append(x[0])
    return maximum,out


@torch.no_grad()
def build(a):
    torch.set_num_threads(1)
    release.legacy().cl.FAST["on"]=False
    past=parent_check(a.checkpoint,"roundtrip.json")
    lines=parent_check(a.contacts,"trailline.json")
    base,d=assembly.load(a.checkpoint,"cpu")
    names,b=assembly.load(a.contacts,"cpu")
    seed=base.core.seed
    assert seed==past["seed"]==lines["seed"] and type(base) is RoundTrip and type(names) is z.LineTrail
    assert lines["fixed"]==2665 and lines["per_line"] and lines["added"]==15329
    equal=compare_inheritance(d,b,("inbox",),EXTRA,())
    assert equal==len(d["model"])-1==len(b["model"])-len(EXTRA)
    assert torch.equal(names.core.code,z.codebook(seed))
    extras={k:b["model"][k] for k in EXTRA}
    assert sum(v.numel() for v in extras.values())==lines["added"]+lines["fixed"]
    assert all(torch.isfinite(z).all() for z in extras.values())
    model=dict(d["model"],**extras)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    cfg=replace(io.Config(**d["config"]),stage="rehearse_postmark")
    src=ck.source()
    meta=dict(stage=cfg.stage,seed=seed,device="cpu",checkpoint_parent=a.checkpoint,
          source=past["sha256"],usd=0.,os_input=False,steps=0,common=equal,contacts=a.contacts,
          donor=lines["sha256"],teacher=lines["teacher"],copied=EXTRA,fixed=lines["fixed"])
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=src,config=asdict(cfg)))
    pt=write(folder,"u001000",dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=src,
                    assembly=meta,model=model))
    net,saved=assembly.load(pt,"cpu")
    assert type(net) is Postmark and saved["assembly"]==meta
    assert all(torch.equal(v,saved["model"][k]) for k,v in model.items())
    gaps=neutral_gap(base,net)
    textgap,dialogue=path_gap(names.core,net.core)
    assert max(gaps)==textgap==0.
    dims=net.dimensions(net.initial(1))
    assert dims["additions"]==past["dimensions"]["additions"]+lines["added"]
    assert dims["state"]["charges"]==past["dimensions"]["state"]["charges"]+4487
    ck.record(folder/"postmark.json",dict(**meta,checkpoint=pt,sha256=fp(pt),verified=True,
              dimensions=dims,neutral=gaps,trace_gap=textgap,dialogue=dialogue))
    print(pt,equal,gaps,textgap,dialogue,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--contacts",required=True)
    p.add_argument("--name",required=True)
    build(p.parse_args())
