"""Require exact equality before sharing the inherited electrical connections."""
import argparse
from dataclasses import asdict,replace
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import accord_exam as ae
import assembly
import checkpoint as ck
import contract as io
from fit_mature import parent_check
from join_postmark import EXTRA,neutral_gap,path_gap
from join_union import compare_inheritance
from preface import Once,WIDTH
import release
from round_trip import RoundTrip
from sift_recent import Recent
from signet import Signet
from thread_memory import ROWS,PREVIOUS
from trainer import now
from visit_full import fp,write


READ=EXTRA+("core.onset.reference","core.preference.weight","core.preference.bias")
LAG=("core.preference.coupling",)
START=tuple("core.launch."+n for n in ("ask.weight","ask.bias","start.weight","start.bias","next"))


def merge(d,r,p):
    checks=[compare_inheritance(d,r,("inbox",),READ+LAG,()),
            compare_inheritance(d,p,("inbox",),READ+START,()),
            compare_inheritance(r,p,LAG,START,())]
    assert checks[0]==checks[1]==len(d["model"])-1 and checks[2]==checks[0]+len(READ)
    mix={k:r["model"][k] for k in READ+LAG}
    mix.update({k:p["model"][k] for k in START})
    assert sum(mix[k].numel() for k in START)==8228
    assert sum(mix[k].numel() for k in LAG)==3362
    assert all(torch.isfinite(tensor).all() for tensor in mix.values())
    return dict(d["model"],**mix),checks,sum(v.numel() for v in mix.values())


@torch.no_grad()
def run(o):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    prior=parent_check(o.checkpoint,"roundtrip.json")
    suffix=parent_check(o.recent,"recent.json")
    onset=parent_check(o.speaker,"prefacer.json")
    seed=prior["seed"]
    assert seed==suffix["seed"]==onset["seed"]
    assert suffix["dock_sha"]==onset["dock_sha"] and onset["copied"]
    base,d=assembly.load(o.checkpoint,"cpu")
    ending,r=assembly.load(o.recent,"cpu")
    words,p=assembly.load(o.speaker,"cpu")
    assert type(base) is RoundTrip and type(ending) is Recent and type(words) is Once
    assert words.core.consume and words.core.mode==ending.core.mode=="late"
    model,proof,amount=merge(d,r,p)
    cfg=replace(io.Config(**d["config"]),stage="rehearse_signet")
    src=ck.source()
    common=dict(seed=seed,stage=cfg.stage,device="cpu",steps=0,usd=0.,os_input=False,
         checkpoint_parent=o.checkpoint,source=prior["sha256"],common=proof,
         recent=o.recent,suffix=suffix["sha256"],speaker=o.speaker,onset=onset["sha256"],
         fixed=2665,extra=amount-2665,dock=onset["dock"],dock_sha=onset["dock_sha"])
    folder=ck.private(o.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**common,config=asdict(cfg),at=now(),sources=src))
    pt=write(folder,"u001000",dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=src,
                   assembly=common,model=model))
    net,saved=assembly.load(pt,"cpu")
    assert type(net) is Signet and saved["assembly"]==common
    assert ck.differences(model,saved["model"])==ck.differences(model,net.state_dict())==0.
    dims=net.dimensions(net.initial(1))
    assert dims["additions"]==prior["dimensions"]["additions"]+amount-2665
    assert dims["state"]["charges"]==prior["dimensions"]["state"]["charges"]+WIDTH+ROWS-PREVIOUS
    assert dims["state"]==onset["dimensions"]["state"]
    gaps=neutral_gap(base,net)
    delta,turns=path_gap(words.core,net.core)
    assert max(gaps)==delta==0.
    ck.record(folder/"signet.json",dict(**common,checkpoint=pt,sha256=fp(pt),verified=True,
                 dimensions=dims,neutral=gaps,trace_gap=delta,dialogue=turns))
    fixture=ae.fixtures(net,seed,o.checkpoint)
    ck.record(folder/"fixture.json",fixture)
    ck.record(folder/"complete.json",dict(checkpoint=pt,tests=len(fixture)))
    print(pt,proof,dims["additions"],sum(dims["state"].values()),gaps,delta,turns,
          sum(r["said"]==r["wanted"] for r in fixture),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for name in ("name","checkpoint","recent","speaker"):
        cli.add_argument("--"+name,required=True)
    run(cli.parse_args())
