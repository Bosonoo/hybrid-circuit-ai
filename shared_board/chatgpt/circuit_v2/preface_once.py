"""Copy the fitted PREFACE contacts unchanged. Spend each request at first use."""
import argparse
from dataclasses import replace,asdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import accord_exam as a
import assembly
import checkpoint as ck
from contract import Config
from fit_mature import parent_check
import preface as p
import release
from trainer import now
from visit_full import write,fp


@torch.no_grad()
def run(o):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    source=parent_check(o.checkpoint,"preface.json")
    base,state=assembly.load(o.checkpoint,"cpu")
    assert type(base) is p.Preface and not base.core.consume
    settings=replace(Config(**state["config"]),stage="rehearse_prefacer")
    folder=ck.private(o.name)
    folder.mkdir(exist_ok=False)
    src=ck.source()
    meta=dict(source,donor=o.checkpoint,donor_sha=source["sha256"],stage=settings.stage)
    for key in ("checkpoint","sha256","verified"):
        meta.pop(key)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=src))
    path=write(folder,"prefacer",dict(state,config=asdict(settings),stamp=settings.stamp(),
                                     assembly=meta,sources=src))
    net,recovered=assembly.load(path,"cpu")
    assert type(net) is p.Once and net.core.consume and net.core.seed==source["seed"]
    assert ck.differences(net.state_dict(),base.state_dict())==0.
    assert ck.differences(net.initial(2),base.initial(2))==0.
    assert net.dimensions(net.initial(1))==source["dimensions"]
    assert ck.differences(state["model"],recovered["model"])==0.
    ck.record(folder/"prefacer.json",dict(**meta,checkpoint=path,sha256=fp(path),verified=True,copied=True))
    fixture=a.fixtures(net,meta["seed"],meta["dock"])
    ck.record(folder/"fixture.json",fixture)
    print(meta["seed"],"unchanged weights",sum(z["said"]==z["wanted"] for z in fixture),"of 12 correct",flush=True)
    ck.record(folder/"complete.json",dict(copied=True,tests=12))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    run(cli.parse_args())
