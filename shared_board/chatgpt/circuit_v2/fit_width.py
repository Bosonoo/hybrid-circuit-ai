"""Fit a width reader and two permission subspaces on practice-only lists."""
import argparse
from dataclasses import replace,asdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F
import assembly
from assent import support
from backoff import Backoff
import checkpoint as ck
from contract import Config
from fit_draft import solve,RIDGE
from fit_mature import parent_check
from fit_two import trace
from join_union import neutral
from paper_window import Pad
from scribe import centred
from trainer import now
from two_paint import capture
from visit_full import write,fp
from width import Width,RANK,LENGTH
import width_world as lab


def train(net,seed):
    # These are observations of line weights and ideal spelling only.
    # No layouts, tool images or data from the held trays are needed.
    n=1024
    g=torch.Generator().manual_seed(lab.TRAIN+seed)
    thick=torch.randperm(n,generator=g)%2
    gain=torch.rand(n,generator=g)*.5+.4
    polarity=torch.where(torch.arange(n)%2==0,-1.,1.)
    a=(torch.arange(11)-5).abs()[None]<=thick[:,None]
    x=(a*gain[:,None]*polarity[:,None]).abs()
    x=F.normalize(x+.01*torch.rand(n,11,generator=g),dim=1)
    y=F.one_hot(thick,2).float()
    net.measure_width.weight.copy_(solve(x,y))
    net.cue_chart.copy_(centred(lab.marker().reshape(1,-1)))
    fitted=(net.measure_width(x)>.75)==y.bool()
    target=(net.measure_width(x)-y).square().mean().sqrt()
    pad=Pad("cpu")
    phrases=lab.practice(seed)
    arms=[trace(net,pad,strings) for strings in phrases]
    ranks=[]
    for j,arm in enumerate(arms):
        basis,s=support(arm.phrase)
        assert len(basis)<=RANK,s[:10]
        net.tool_words[j,:len(basis)].copy_(basis)
        ranks.append(len(basis))
    decisions=[]
    for j,arm in enumerate(arms):
        chosen=net.recognise_tool(arm)
        ok=capture(arm,net.tool_words[j])[1]&chosen[:,j:j+1].bool()
        decisions.append(dict(n=len(chosen),right=int(ok.sum()),wrong=int(chosen[:,1-j].sum()),
                 distinct=len(set(phrases[j]))))
    return dict(ridge=RIDGE,samples=n,matched=int(fitted.all(1).sum()),error=float(target),
             trained=decisions,ranks=ranks,passed=bool(fitted.all() and all(q["right"]==q["n"] for q in decisions)))


@torch.no_grad()
def join(a):
    base=parent_check(a.checkpoint,"backoff.json")
    assert base["replay"]["passed"]
    origin,saved=assembly.load(a.checkpoint,"cpu")
    assert type(origin) is Backoff
    cfg=replace(Config(**saved["config"]),stage="rehearse_width")
    net=assembly.architecture(cfg.stage)(cfg.seed).eval()
    assert type(net) is Width
    src=ck.source()
    for key in ("reflect","mirror","mirror_edge","backoff","contact_time","scribe","scriber","two_paint","rejoin"):
        assert saved["sources"][key+".py"]==src[key+".py"]
    missing,extra=net.load_state_dict(saved["model"],strict=False)
    assert set(missing)=={"measure_width.weight","cue_chart","tool_words"} and not extra
    net.core.refresh()
    info=dict(seed=cfg.seed,stage=cfg.stage,source=base["sha256"],checkpoint_parent=a.checkpoint,
              device="cpu",steps=0,solves=1,svd=2,origin=lab.TRAIN+cfg.seed,usd=0,os_input=False)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=src,config=asdict(cfg)))
    scores=train(net,cfg.seed)
    ck.record(folder/"fitting.json",scores)
    live=net.initial(2)
    obs=neutral(live)
    out,state,p=net.tick(obs,live)
    delta=ck.differences((out,state[:-1],p),origin.tick(obs,origin.initial(2)))
    assert delta==0. and not state.examples.any()
    path=write(folder,"u001000",dict(saved,config=asdict(cfg),stamp=cfg.stamp(),model=net.state_dict(),
                  sources=src,assembly=info))
    again,d=assembly.load(path,"cpu")
    assert all(torch.equal(x,d["model"][k]) for k,x in saved["model"].items())
    assert ck.differences(again.tick(obs,again.initial(2)),(out,state,p))==0.
    dims=net.dimensions(live)
    assert dims["additions"]==base["dimensions"]["additions"]+256+22+net.tool_words.numel()
    assert sum(dims["state"].values())==sum(base["dimensions"]["state"].values())+2*LENGTH
    ck.record(folder/"width.json",dict(**info,neutral=delta,scores=scores,checkpoint=path,sha256=fp(path),
                  dimensions=dims,verified=True))
    print(path,delta,dims["additions"],sum(dims["state"].values()),scores,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    join(p.parse_args())
