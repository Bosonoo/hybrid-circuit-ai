"""Repeat a fact on the same marked display. No change to the physical policy."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import penpal as p
from folio_origin import lesson,calibrated,restored,practice
from salute import Salute
from restate import Restate
from reconnect import Relink


def subjects():
    profile=p.subjects()
    for r in profile:
        old,new=r["name"],r["corrected"]
        assert old!=new and len(old)==len(new)
        item=r["turns"]
        prompt,answer=item[1]
        last,result=item[2]
        assert prompt.endswith(new+".\nA: ") and answer.endswith(new+".") and result.endswith(new+".")
        item[1]=(prompt.removesuffix(new+".\nA: ")+old+".\nA: ",answer.removesuffix(new+".")+old+".")
        item[2]=(last,result.removesuffix(new+".")+old+".")
        r["corrected"]=old
    return profile


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    net,d=p.assembly.load(a.checkpoint,a.device)
    kind=d["config"]["stage"].removeprefix("rehearse_")
    assert type(net) is {"restate":Restate,"greet":Salute,"caser":Relink}[kind]
    meta=p.parent_check(a.checkpoint,kind+".json")
    assert net.core.seed==meta["seed"]
    case=lesson(meta,p.parent_check)
    base=restored(calibrated(case,p.parent_check),p.parent_check)
    _,line=practice(base,p.parent_check)
    training=p.data(p.ck.locate(line["checkpoint"]).parent,"practice")
    profile=subjects()
    assert training["sha256"]==line["teacher"]
    assert not {z["name"] for z in profile}.intersection(training["practice"])
    folder=p.ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(checkpoint=a.checkpoint,seed=net.core.seed,sha256=meta["sha256"],method=kind,origin=p.ORIGIN,
              n=len(profile),ticks=p.ui.TICKS,block=p.BLOCK,updates=0,usd=0.,os_input=False,device=a.device)
    p.ck.record(folder/"settings.json",dict(**info,at=p.now(),profile=profile,sources=p.ck.source()))
    p.run_mode(net,p.Pad(a.device),profile,"clean",folder,None)
    p.ck.record(folder/"reprise.json",info)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--device",required=True,choices=["cpu","cuda"])
    run(cli.parse_args())
