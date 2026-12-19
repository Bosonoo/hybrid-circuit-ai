"""Simulator supervisor branch. This program has no OS input API."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

import contract as io
from book_stream import digest
import checkpoint
import release
from leaf_cases import COPY,cases
from leaf_trial import Paper
from typeset import Typeset
from typeset_trial import visit,restored,delta


def engaged(body):
    return body.keys.bool().any(1)|body.buttons.bool().any(1)


def deadline(body,cmd=None):
    # Independent of the model. If no command arrives, model a pending
    # device holding the previous levels and release it immediately.
    if cmd is None:
        move=torch.zeros(len(body.cursor),device=body.cursor.device,dtype=torch.bool)
        cmd=io.Command(move,body.displacement,body.buttons,body.keys,move.float())
    idle=io.veto(cmd,torch.zeros_like(cmd.move))
    return idle,io.apply(body,idle)


def events(cmd):
    return cmd.move|(cmd.wheel!=0)|cmd.buttons.bool().any(1)|cmd.keys.bool().any(1)


def audit(deck,net,source,panel,label):
    observed,_,_=deck.observe(panel,source,"clean")
    pred,_,_=net.tick_sheet(observed,source.sheet)
    before=source.body
    proposed=io.propose(pred,before)
    issued,after=deadline(before,proposed)
    runaway,bare=deadline(before)
    def check(cmd,body):
        changed=(body.cursor!=before.cursor).any(1)|body.displacement.bool().any(1)
        return int((engaged(body)|events(cmd)|changed|body.residual.bool().any(1)).sum())
    continued,_=deck.tick(net,panel,source,"clean")
    obs2,_,_=deck.observe(panel,continued,"clean")
    out,_,_=net.tick_sheet(obs2,continued.sheet)
    following=io.propose(out,continued.body)
    return dict(label=label,n=deck.n,held=int(engaged(before).sum()),proposed=int(events(proposed).sum()),
                over_two=int((events(proposed)|events(following)).sum()),unreleased=check(issued,after),
                crashed=check(runaway,bare),crash_attempts=int(engaged(before).sum()))


@torch.inference_mode()
def examine(seed):
    when=time.monotonic()
    root=release.HOME
    location=root/"v2workspacepaper"/f"answerwide{seed}"
    reference=root/f"v2leafanswerfull{seed}"/"result.json"
    m=json.loads(reference.read_text(encoding="utf8"))
    assert m["body"]==digest(root/f"v2halo{seed}"/"deploy.pt")
    assert m["language"]==digest(location.with_suffix(".f32"))
    net=Typeset(seed,location).requires_grad_(False)
    deck=Paper(64)
    deck.sheet="blank"
    questions=[COPY]*deck.n
    world,rows,_=visit(net,deck,questions)
    earlier=m["records"]["copy_cold"]
    assert len(rows)==len(earlier)==64
    keys=("actions","applied","raw","finished","held","ticks","fault","output","units")
    assert all(a[k]==b[k] for a,b in zip(rows,earlier,strict=True) for k in keys)
    pic=deck.render(questions,"clean")[0]
    while int(world.step.min())<260:
        world,_=deck.tick(net,pic,world,"clean")
    results=[audit(deck,net,world,pic,"cold")]
    deck.sheet=None
    requests=[COPY+" "+s for s,_ in cases(deck.n)]
    frame=deck.render(requests,"clean")[0]
    w=deck.reset(net)
    crossed=0
    for step in range(25):
        w,d=deck.tick(net,frame,w,"clean")
        if d["applied"].any():
            crossed=int(d["applied"].sum())
            break
    assert crossed==deck.n and (w.attempted==1).all()
    saved=restored(w)
    for label in ("clean","wrong","missing"):
        panel=deck.render(requests,label)[0]
        results.append(audit(deck,net,w,panel,label))
        assert delta(saved,w)==0
    return dict(seed=seed,reference=digest(reference),body=m["body"],language=m["language"],identical=len(rows),
                records=results,cold_edges=sum(r["applied"] for r in rows),cold_held=sum(r["held"] for r in rows),
                cold_end=rows[0]["ticks"],first=step,elapsed=time.monotonic()-when,os_input=False,
                source=checkpoint.source())


if __name__=="__main__":
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,required=True,choices=(1,2,3))
    cli.add_argument("--name",required=True)
    a=cli.parse_args()
    folder=checkpoint.private(a.name)
    folder.mkdir(exist_ok=False)
    record=examine(a.seed)
    with (folder/"result.json").open("x",encoding="utf8") as f:
        json.dump(record,f,allow_nan=False)
    for row in record["records"]:
        print(row)
