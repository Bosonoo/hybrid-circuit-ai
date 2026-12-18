"""Practice-only direct stimulation and fit for ordered consent."""
import argparse
from dataclasses import asdict,replace
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
from assent import support
import checkpoint as ck
import contract as io
from ground import Easel
import order_world as world
from paper_window import Pad
from series_order import K,RANK,LIMIT,Ordered,charge,residual,rotate
from trainer import now
from visit_full import fp,write


def stimulation(net,pad,lines,step=rotate):
    lengths=torch.tensor(list(map(len,lines)))
    ids=torch.tensor([pad.encode(s)+[0]*(int(lengths.max())-len(s)) for s in lines])
    values=torch.zeros(len(lines),2*K)
    prev=torch.zeros((len(lines),1),dtype=torch.bool)
    for j,idx in enumerate(ids.unbind(1)):
        alpha=net.spelling_active[idx]>.5
        values=charge(values,net.spelling_signs[idx,:K],alpha,prev,(j<lengths)[:,None],step)
        prev=alpha
    return values[:,K:]


@torch.no_grad()
def fit(a):
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Easel
    seed=parent.core.seed
    src=ck.source()
    for m in ("ground","afterimage","analog","assent","alias_memory","alias_school",
              "chipview","twin","house","desk","weave","word_contact","contract"):
        assert d["sources"][m+".py"]==src[m+".py"],m
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    import word_clock
    model_class=word_clock.Cadence if a.cadence else Ordered
    excite=word_clock.stimulation if a.cadence else stimulation
    target="rehearse_cadence" if a.cadence else "rehearse_series_order"
    cfg=replace(io.Config(**d["config"]),stage=target)
    info=dict(seed=seed,parent=a.checkpoint,digest=fp(a.checkpoint),device="cpu",stage=cfg.stage,
              solves=1,updates=0,os_input=False,usd=0,origin=world.TRAIN+seed,threshold=LIMIT)
    ck.record(folder/"settings.json",dict(**info,at=now(),config=asdict(cfg),sources=src))
    x=excite(parent,Pad("cpu"),world.practise(seed))
    b,s=support(x)
    assert b.shape==(RANK,K),s[:8]
    model=model_class(seed).eval()
    missing,unexpected=model.load_state_dict(parent.state_dict(),strict=False)
    assert missing==["chronology_basis"] and not unexpected
    model.chronology_basis.copy_(b)
    model.core.refresh()
    dist=residual(x,model.chronology_basis)
    assert (dist<=LIMIT).all()
    stats=dict(n=len(x),direct=True,rank=len(b),coefficients=b.numel(),max_error=float(dist.max()),
               accepted=int((dist<=LIMIT).sum()),singular=s[:RANK+2].tolist())
    obj=dict(d,config=asdict(cfg),model=model.state_dict(),stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000250",obj)
    restored,check=assembly.load(pt,"cpu")
    assert type(restored) is model_class
    for k in ("ctx","scene","stream_position","optimizer","scheduler","random","model"):
        assert ck.differences(check[k],obj[k])==0.,k
    for k,v in parent.state_dict().items():
        assert torch.equal(check["model"][k],v),k
    ck.record(folder/"series.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
                 dimensions=restored.dimensions(restored.initial(1)),practice=stats))
    print(pt,stats,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    cli.add_argument("--cadence",action="store_true")
    fit(cli.parse_args())
