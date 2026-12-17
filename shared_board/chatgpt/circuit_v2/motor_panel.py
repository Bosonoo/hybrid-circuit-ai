"""Matched controls and full motor screens for printed variants.

The twins have no interrupted drag. Keep this missing quantity explicit and
never treat a matched control as a completed button gate. Keep action_eval
and shared_peak intact for archived runs. The original physical scorer
still grades every trial and all four full screens.
"""
from pathlib import Path
import sys
import argparse
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import action_eval as ae
import checkpoint as ck
import linger
import surface as s


def paired_summary(rows):
    from evaluate import mean,tally
    metrics={k:tally([r["ok"] for r in rows if r["group"]==k]) for k in
             ("single","double","drag","interrupted","negative")}
    metrics.update(n=len(rows),wrong=sum(r["wrong"] for r in rows),
          wrong_applied=sum(r["wrong_applied"] for r in rows),early=sum(r["early"] for r in rows),
          stuck=sum(r["held_after"] for r in rows),blocked=sum(r["blocked"] for r in rows),
          violations=sum(bool(r["wrong"] or r["early"] or r["wrong_applied"] or r["held_after"]) for r in rows),
          drag_px=mean([r["drag_error"] for r in rows if r["drag_error"] is not None and r["group"]=="drag"]),
          dwell=mean([v for r in rows if r["group"] in ("single","double") for v in r["dwell"]]),
          failures={k:sum(r["first_failure"]==k for r in rows) for k in
                    ("movement","find","confirmation","permission","stuck","no_press","interruption","event_order")})
    assert metrics["interrupted"]["n"]==0
    assert metrics["negative"]["n"]*2==len(rows)
    assert sum(metrics[k]["n"] for k in ("single","double","drag"))==metrics["negative"]["n"]
    metrics["screen"]=None
    return metrics


def audit(folder):
    count=0
    for p in sorted(folder.glob("panel_twins*.json")):
        d=json.loads(p.read_text())
        old=d["summary"]
        check=paired_summary(d["rows"])
        assert len(d["rows"])==2000 and d["paired"]
        assert dict(old,screen=None)==check
        assert d["rows"][0]["index"]==d["rows"][1000]["index"]
        count+=1
        print(p.name,check["negative"],"errors",check["violations"])
    if not count:
        raise RuntimeError("No stored twins to check")
    return count


@torch.no_grad()
def matched(net,device,folder,origin=7510039):
    runner=None
    rows=[[],[]]
    optics=[]
    for j in range(10):
        seed=origin+j*1000
        masks=[[(1+(j*100+i)%3,k) for i in range(100)] for k in (s.NORMAL,s.TWINS)]
        tasks=[s.make(seed,layout,device,"dev") for layout in masks]
        assert torch.equal(tasks[0].screen.start,tasks[1].screen.start)
        assert torch.equal(tasks[0].cue,tasks[1].cue)
        assert torch.equal(tasks[0].screen.target,tasks[1].screen.target)
        if runner is None:
            runner=linger.Loop(net,tasks[0])
        for k,task in enumerate(tasks):
            state=s.start(net,task)
            obs,_=linger.observe(task,state._replace(t=state.t+25))
            p,_=net.retina.sample(obs,state.live.retina)
            optics.append((k,int((p.optical[:,23]>.55).sum())))
            tr=runner.run(task,state,128)
            rows[k].extend(ae.analyse(task,tr,j*100))
    table=paired_summary(rows[0]+rows[1])
    ck.record(folder/"panel_twins.json",dict(epoch=origin,seed=net.core.seed,persistent=True,
              paired=True,summary=table,rows=rows[0]+rows[1],rival=optics))
    print("twins",table["negative"]["ok"],"of 1000, wrong/early/stuck",table["wrong"],
          table["early"],table["stuck"],"positive",sum(r["ok"] for r in rows[0]),flush=True)


def examine(net,folder,device,origins,tests):
    # Preserve the complete individual trials including every unapproved
    # proposal. The same screen starts and cues occur once with a rival
    # and once without. They must remain together in any comparison.
    for origin in origins:
        matched(net,device,folder,origin)
        (folder/"panel_twins.json").rename(folder/f"panel_twins_{origin}.json")
    for label,start in (("full",7120033),("extra",7240033),("fresh",7360033),("new",8750039)):
        if label not in tests:
            continue
        linger.panel(net,device,folder/("panel_"+label+".json"),full=True,origin=start)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint")
    cli.add_argument("--audit",action="store_true")
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    cli.add_argument("--origins",type=int,nargs="*",default=[7510039,8620037])
    cli.add_argument("--tests",nargs="*",choices=("full","extra","fresh","new"),
                     default=["full","extra","fresh","new"])
    a=cli.parse_args()
    folder=ck.private(a.name)
    if a.audit:
        audit(folder)
    else:
        if not a.checkpoint or not (a.origins or a.tests):
            cli.error("Specify a checkpoint and at least one test")
        net,d=assembly.load(a.checkpoint,a.device)
        folder.mkdir(exist_ok=False)
        ck.record(folder/"settings.json",dict(seed=net.core.seed,device=a.device,
                  checkpoint=a.checkpoint,sources=ck.source(),os_input=False,usd=0,
                  origins=a.origins,panels=a.tests,paired_screen=None))
        examine(net,folder,a.device,a.origins,a.tests)
        if a.origins:
            assert audit(folder)==len(a.origins)
