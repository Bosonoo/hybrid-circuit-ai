"""Store a private derivative with different competition and identical weights."""
from dataclasses import asdict,replace
from pathlib import Path
import argparse
import sys
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
import contract as io
from fit_mature import parent_check
from pane_field import Frame
from pane_sizes import Sized
from phase_field import Neighbour
from trainer import now
from visit_full import write,fp


@torch.no_grad()
def build(a):
    phase=a.study is not None
    record=parent_check(a.checkpoint,"sizes.json" if phase else "lens_fit.json")
    older,d=assembly.load(a.checkpoint,"cpu")
    assert type(older) is (Sized if phase else Frame)
    seed=older.core.seed
    source=ck.source()
    for stem in ("rejoin","mature","steady","two_paint","contract","fine","duet","pending"):
        assert source[stem+".py"]==d["sources"][stem+".py"]
    study=None
    if phase:
        from phase_scores import judge,verify
        folder=ck.private(a.study)
        settings=json.loads((folder/"settings.json").read_bytes())
        assert settings["checkpoint"]==a.checkpoint and settings["seed"]==seed
        assert source["phase_field.py"]==settings["sources"]["phase_field.py"]
        controls=json.loads((folder/"phase_study.json").read_bytes())["measures"]
        assert len(controls)==8
        checked=[]
        for j,m in enumerate(controls):
            artifact=json.loads((folder/f"alignment_{j}.json").read_bytes())
            assert all(artifact[k]==v for k,v in m.items())
            verify(artifact)
            checked.append(judge(m))
        study=dict(run=a.study,measured=checked)
    stage="rehearse_phase_view" if phase else "rehearse_sizes"
    cfg=replace(io.Config(**d["config"]),stage=stage)
    net=assembly.architecture(stage)(seed).eval()
    net.load_state_dict(older.state_dict(),strict=True)
    net.core.refresh()
    assert type(net) is (Neighbour if phase else Sized) and ck.differences(net.initial(2),older.initial(2))==0.
    state=older.initial(2)
    neutral=io.Observation(torch.ones(2,3,128,128)*.5,torch.full((2,2),56.),torch.zeros(2,2),
         state.held[:,:3],state.held[:,3:],torch.full((2,),.02),torch.zeros(2),
         torch.ones(2,dtype=torch.bool))
    expect=older.tick(neutral,state)
    assert ck.differences(net.tick(neutral,state),expect)==0.
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    info=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=record["sha256"],
              updates=0,solves=0,device="cpu",os_input=False,usd=0)
    if phase:
        info["study"]=study
    ck.record(out/"settings.json",dict(**info,at=now(),sources=source,config=asdict(cfg)))
    payload=dict(d,model=net.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),sources=source,traces=info)
    pt=write(out,"u000600",payload)
    restored,x=assembly.load(pt,"cpu")
    assert type(restored) is type(net) and ck.differences(payload,x)==0.
    assert ck.differences(restored.tick(neutral,restored.initial(2)),expect)==0.
    assert ck.differences(x["model"],d["model"])==0.
    ck.record(out/("neighbour.json" if phase else "sizes.json"),dict(**info,verified=True,checkpoint=pt,sha256=fp(pt),
          neutral=0.,dimensions=restored.dimensions(restored.initial(1))))
    print(pt,stage,"unchanged weights and neutral state",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--study",help="Matched phase-control result for the narrower aperture")
    build(p.parse_args())
