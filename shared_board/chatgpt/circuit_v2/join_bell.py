"""Copy fixed timing elements into ROUNDTRIP. Require unchanged inherited weights."""
import argparse
from dataclasses import asdict,replace
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import bell
import bell_world as w
import checkpoint as ck
import checks
import contract as io
from fit_mature import parent_check
import release
from trainer import now
from visit_full import fp,read,write


def compare(net,base):
    panel=w.deck(3)
    before=base.initial(w.BATCH)
    after=net.initial(w.BATCH)
    body=io.rest(panel.scene.start)
    gaps=[]
    for k in range(5):
        obs=w.frame(panel,k,body,"plain")
        out,before,packet=base.tick(obs,before)
        other,after,new=net.tick(obs,after)
        gaps.append(ck.differences((out,before,packet),(other,bell.Loaded(*after[:-1]),new)))
        body=io.apply(body,io.propose(out,body))
    return gaps


@torch.no_grad()
def build(o):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    ref=parent_check(o.checkpoint,"roundtrip.json")
    base,state=assembly.load(o.checkpoint,"cpu")
    seed=base.core.seed
    assert seed==ref["seed"] and type(base) is bell.RoundTrip and ref["neutral"]==0.
    source=ck.private(o.timing)
    parent=json.loads((source/"ready.json").read_bytes())
    assert parent["seed"]==seed and fp(parent["checkpoint"])==parent["sha256"]
    snapshot=read(parent["checkpoint"],"cpu")
    root=ck.private(o.name)
    root.mkdir(exist_ok=False)
    code=ck.source()
    details=dict(seed=seed,source=ref["sha256"],parent=o.checkpoint,proof=parent["proof"],
                 donor=parent["sha256"],timing=parent["checkpoint"],added=200,fixed=88,state=26,
                 device="cpu",usd=0.,updates=0,os_input=False)
    ck.record(root/"settings.json",dict(**details,at=now(),sources=code))
    original=checks.retention(base,seed)
    ck.record(root/"original.json",original)
    for arm,model in bell.CHOICES.items():
        a=snapshot["states"][arm]
        extra=dict(bell_map=a["projection"],bell_rate=a["rate"],bell_levels=a["readout"],
                   bell_sense=snapshot["weights"][arm])
        assert not extra.keys()&state["model"].keys() and sum(v.numel() for v in extra.values())==288
        stage="rehearse_bell_"+arm
        settings=replace(io.Config(**state["config"]),stage=stage)
        meta=dict(**details,arm=arm,stage=stage)
        weights=dict(state["model"],**extra)
        pt=write(root,arm,dict(state,model=weights,config=asdict(settings),stamp=settings.stamp(),
                               assembly=meta,sources=code))
        net,saved=assembly.load(pt,"cpu")
        assert type(net) is model and saved["assembly"]==meta
        assert ck.differences(net.state_dict(),weights)==0.
        dims=net.dimensions(net.initial(1))
        assert dims["additions"]==ref["dimensions"]["additions"]+200 and dims["state"]["timing"]==26
        error=compare(net,base)
        sample=checks.retention(net,seed)
        assert sample["answers"]==original["answers"] and max(error)==0.
        ck.record(root/(arm+".json"),dict(**meta,checkpoint=pt,sha256=fp(pt),verified=True,
            dimensions=dims,errors=error,fixture=sample))
        print(seed,arm,"weight check and neutral control",error,flush=True)
    ck.record(root/"complete.json",details)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--timing",required=True)
    cli.add_argument("--name",required=True)
    build(cli.parse_args())
