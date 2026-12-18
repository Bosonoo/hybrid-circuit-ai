"""Estimate two optical contacts. Reuse the physical key and confirmation fit."""
import argparse
from dataclasses import asdict,replace
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from torch.nn.functional import normalize
import assembly
import contract as io
import checkpoint as ck
from fit_mature import parent_check
from join_union import neutral
from mirror import Mirror
from page import header
import paper_window as w
from scribe import Scribe,centred,found,agree
from scribe_window import sheets
from trainer import now
from visit_full import write,fp


TRAIN=17612011
EXAM=17622017


def random_view(g,n,faint):
    level=torch.rand(n,1,generator=g)
    amplitude=.055+.20*level if faint else .40+.49*level
    value=(1.-amplitude)*torch.rand(n,1,generator=g)
    direction=(torch.arange(n)%2==1)[:,None]
    def display(mark):
        image=value+amplitude*mark
        return torch.where(direction,1.-image,image)
    return display


def prototype(image,g):
    view=random_view(g,256,False)(image.flatten()[None])
    z=centred(view)
    z[1::2]*=-1.
    return normalize(z.mean(0,keepdim=True),dim=1)


def verify(net,pad,seed):
    g=torch.Generator().manual_seed(EXAM+seed)
    n=4096
    view=random_view(g,n,True)
    art=sheets("cpu").flatten()[None]
    stop=pad.glyphs[0,65].flatten()[None]
    style=torch.randint(2,(n,),generator=g)
    chars=torch.arange(n)%95
    other=(chars+torch.randint(1,95,(n,),generator=g))%95
    letters=pad.atlas[style,chars].flatten(1)
    different=pad.atlas[style,other].flatten(1)
    title=found(view(art),net.source_mark)
    correct=found(view(stop),net.line_end)
    false=found(view(letters),net.line_end)
    no=found(view(torch.cat((letters,different),1)),net.source_mark)
    pairs=agree(view(letters),view(letters))
    comparator=agree(view(letters),view(different))
    targets=pad.caret.expand(n,-1,-1).flatten(1)
    crossed=pad.cross.expand(n,-1,-1).flatten(1)
    focus=found(view(targets),net.caret)
    wrong=found(view(crossed),net.caret)
    seen={k:int(x.sum()) for k,x in (("sign",title),("end",correct),("false_end",false),("false_sign",no),
          ("same",pairs),("mismatch",~comparator),("focus",focus),("wrong",wrong))}
    passed=all(seen[k]>=.99*n for k in ("sign","end","same","mismatch","focus")) and not any(
            seen[k] for k in ("false_end","false_sign","wrong")) and seen["mismatch"]==n
    return dict(**seen,n=n,distinct=int(chars.unique().numel()),passed=passed)


@torch.no_grad()
def fit(a):
    source=parent_check(a.checkpoint,"mirror.json")
    checked=ck.private(ck.locate(a.checkpoint).parent.name+"history")/"replayed.json"
    replay=json.loads(checked.read_bytes())
    assert source["settled"]["passed"] and replay["original"]==source["sha256"] and replay["passed"]
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Mirror
    seed=parent.core.seed
    cfg=replace(io.Config(**d["config"]),stage="rehearse_scribe")
    target=assembly.architecture(cfg.stage)(seed)
    assert type(target) is Scribe
    missing,extra=target.load_state_dict(d["model"],strict=False)
    assert set(missing)=={"source_mark","line_end"} and not extra
    target.core.refresh()
    src=ck.source()
    for k in ("page","focus","mirror_edge","mirror","quiet_ink","recital","keystroke","local_order"):
        assert src[k+".py"]==d["sources"][k+".py"]
    pad=w.Pad("cpu")
    g=torch.Generator().manual_seed(TRAIN+seed)
    target.source_mark.copy_(prototype(sheets("cpu"),g))
    target.line_end.copy_(prototype(pad.glyphs[0,65],g))
    assert torch.equal(pad.glyphs[1,65],pad.glyphs[0,65])
    blank=torch.zeros(1,3,128,128)
    blank[:,:,:16,16:32]=sheets("cpu")
    assert not header(blank).any()
    s=target.initial(2)
    obs=neutral(s)
    z,current,trace=target.tick(obs,s)
    change=ck.differences((z,current[:-1],trace),parent.tick(obs,parent.initial(2)))
    assert change==0.
    scores=verify(target,pad,seed)
    info=dict(usd=0,os_input=False,stage=cfg.stage,seed=seed,origin=TRAIN+seed,exam=EXAM+seed,
          source=source["sha256"],checkpoint_parent=a.checkpoint,steps=0,examples=256,device="cpu")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**info,sources=src,at=now(),config=asdict(cfg)))
    p=write(folder,"u000400",dict(d,config=asdict(cfg),stamp=cfg.stamp(),model=target.state_dict(),
                         sources=src,calibration=info))
    again,v=assembly.load(p,"cpu")
    assert all(torch.equal(x,v["model"][k]) for k,x in d["model"].items())
    assert ck.differences(again.tick(obs,again.initial(2)),(z,current,trace))==0.
    dims=target.dimensions(s)
    assert dims["additions"]==source["dimensions"]["additions"]+384
    ck.record(folder/"scribe.json",dict(**info,checkpoint=p,sha256=fp(p),scores=scores,
                 dimensions=dims,neutral=change,verified=True))
    print(p,scores,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    fit(p.parse_args())
