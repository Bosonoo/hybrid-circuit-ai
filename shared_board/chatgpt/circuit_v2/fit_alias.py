"""Learn three consent/address projections without changing the released hand."""
import argparse
from dataclasses import asdict,replace
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import alias_school as school
from alias_memory import Alias,grown,prefix
import assembly
import checkpoint as ck
import contract as io
from fit_draft import solve
from paper_window import Pad
from paperlight import Studio
from trainer import now
from visit_full import fp,write
from weave import replay


@torch.no_grad()
def fit(a):
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Studio
    src=ck.source()
    for k in ("desk","rearm","mini_windows","weave","word_contact","duet","content",
              "fine","paint_proof","contract","desk_test","desk_grade","desk_ui","paperlight"):
        assert src[k+".py"]==d["sources"][k+".py"],k
    base=json.loads((ck.locate(a.checkpoint).parent/"illumination.json").read_bytes())
    assert base["verified"] and fp(a.checkpoint)==base["sha256"]
    seed=parent.core.seed
    cfg=replace(io.Config(**d["config"]),stage="rehearse_alias")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=seed,parent=a.checkpoint,digest=fp(a.checkpoint),device="cpu",arm="alias",
              solves=1,updates=0,os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=src,config=asdict(cfg)))
    model=Alias(seed).eval()
    err=model.load_state_dict(parent.state_dict(),strict=False)
    assert err.missing_keys==["enrol.weight"] and not err.unexpected_keys
    model.core.refresh()
    prompts,labels=zip(*school.teaching(seed))
    q=replay(model,Pad("cpu"),prompts)
    feature=prefix(q)
    y=torch.tensor(labels,dtype=torch.float32)
    model.enrol.weight.copy_(solve(feature,y))
    actual=model.enrol(feature)
    correct=(actual>.80)==(y>.5)
    practice=dict(n=len(y),direct_spelling=True,positive=y.sum(0).tolist(),
                  concordance=correct.sum(0).tolist(),exact=int(correct.all(1).sum()),
                  peak_negative=float(actual[y==0.].max()),minimum_positive=float(actual[y==1.].min()))
    for key,value in parent.state_dict().items():
        assert torch.equal(value,model.state_dict()[key])
    ctx=dict(d["ctx"],live=grown(d["ctx"]["live"]))
    obj=dict(d,model=model.state_dict(),ctx=ctx,config=asdict(cfg),
             stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000250",obj)
    restored,saved=assembly.load(pt,"cpu")
    assert type(restored) is Alias
    for k in ("ctx","scene","stream_position","optimizer","scheduler","random","model"):
        assert ck.differences(saved[k],obj[k])==0.,k
    ck.record(folder/"enrol.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
              dimensions=restored.dimensions(restored.initial(1)),practice=practice))
    print(pt,practice,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    fit(p.parse_args())
