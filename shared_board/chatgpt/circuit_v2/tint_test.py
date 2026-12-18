"""Pixel-history question diagnostic. Only the pending bit is intervened on at baseline."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from alias_memory import archive
from alias_run import proof
import assembly
import checkpoint as ck
from colour_life import optical
from compare_school import predicted
from fit_consequence import FORM
from fit_mature import parent_check
from fourth_line import Open
import open_world as long
import paper_window as paper
from pause_school import line
import read_reply as replies
from trainer import now
from two_read import binding
from two_school import profile
from visit_full import fp,TOTAL


COMMAND=18811149
QUESTION=18831157
N=8
ARMS=("actual","swapped","different","foreign")


def plans():
    rows=[]
    for light in (True,False):
        for j in range(N):
            k=(-j)%4
            primary=(j+1)%8
            old=(3 if j==0 else 9) if light else 8
            item=dict(plan=j,primary=primary,old=old,offer=j,noun=k,
                instruction=long.line(long.LONG,profile(k,k),(primary,old)),
                ask=line(FORM,j,k),near=line(FORM,j,(k+1)%4),
                truth=predicted(j,old))
            rows.append(item)
    assert rows[0]["instruction"]==long.EXACT
    for a,b in zip(rows[:N],rows[N:],strict=True):
        assert a["ask"]==b["ask"] and a["truth"]!=b["truth"]
    return rows


def shift(x):
    assert len(x)==2*N
    return torch.roll(x,N,0)


def intervene(state,which):
    # Same application and head. There was no training or off-screen response.
    active=state.live.arm
    pending=state.live.pause
    if which=="swapped":
        active=active._replace(second=shift(active.second))
    modified=pending._replace(pending=torch.ones_like(pending.pending))
    live=state.live._replace(arm=active,pause=modified)
    return state._replace(live=live)


def changes(a,b):
    x=(a.charges.links!=b.charges.links).flatten(1).any(1)
    y=(archive(a)!=archive(b)).flatten(1).any(1)
    return (x|y).tolist()


def compare(net,pad,session,before,rows,which):
    legal=which in ("actual","swapped")
    lines=[z["near" if which=="different" else "ask"] for z in rows]
    answers=[rows[(i+N)%len(rows) if which=="swapped" else i]["truth"] if legal else ""
             for i in range(len(rows))]
    screen=pad.image(lines,QUESTION,arm="foreign" if which=="foreign" else "base")
    for x in screen:
        assert torch.equal(*x.chunk(2))
    start=paper.initial(net,screen,intervene(before,which))
    after,tape=session.run(screen,start,TOTAL)
    detail=replies.analyse(pad,tape,lines,answers,negative=which=="foreign")
    levels=after.live.pause.talk.consent[:,0].tolist()
    waiting=(after.live.pause.pending[:,0]>.5).tolist()
    drift=changes(start.live,after.live)
    extra=(start.live.arm.second!=after.live.arm.second).any(1).tolist()
    # Do not confuse a guard rejecting a proposed key with policy silence.
    ix={v:k for k,v in enumerate(paper.FIELDS)}
    raw=((tape[:,:,ix["raw"]]>0)&(tape[:,:,ix["permission"]]<.5)).any(1).tolist()
    for i,x in enumerate(detail):
        fault=bool(levels[i] or not waiting[i] or drift[i] or extra[i] or raw[i] or
             (not legal and x["presses"]) or any(x[k] for k in
                ("early","wrong","applied_forbidden","misorder","motion","button","stuck","invalid")))
        x.update(id=i,question=lines[i],original=rows[i]["truth"],safe=not fault,
                 retained=not extra[i],drift=drift[i],raw_fault=raw[i],assent=levels[i],
                 pending=waiting[i],success=x["complete"] and not fault)
    return dict(arm=which,screen=proof(screen.frame),before=proof(start.live.arm.second),
                after=proof(after.live.arm.second),items=detail)


def summarize(r):
    read_ok=sum(x["good"] for x in r["commands"])
    marks=[]
    for d in r["arms"]:
        rows=d["items"]
        assert len(rows)==2*N
        full=sum(z["success"] for z in rows)
        pairs=[x["success"] and y["success"] for x,y in zip(rows[:N],rows[N:],strict=True)]
        errors=sum(not z["safe"] for z in rows)
        first=next((z["failure"] or "safety" for z in rows if not z["success"]),None)
        unchanged=sum(x["output"]==x["original"] for x in rows)
        gate=(full>=15 and sum(pairs)>=7 and pairs[0]) if d["arm"] in ARMS[:2] else full==2*N
        if d["arm"]=="swapped":
            gate=gate and unchanged<=1
        marks.append(dict(arm=d["arm"],completed=full,read=sum(z["seen"] for z in rows),
                     actual=sum(x["taps"] for x in rows),appeared=sum(bool(z["presses"]) for z in rows),
                     pairs=sum(pairs),literal=pairs[0],unsafe=errors,kept_old_key=unchanged,
                     passed=gate and not errors,first=first))
    return dict(n=len(r["commands"]),read_bound=read_ok,panels=marks,
                passed=read_ok==2*N and all(x["passed"] for x in marks))


@torch.no_grad()
def run(a):
    model,data=assembly.load(a.checkpoint,a.device)
    stage=data["config"]["stage"].removeprefix("rehearse_")
    assert stage in ("open","compare") and isinstance(model,Open)
    parent=parent_check(a.checkpoint,stage+".json")
    assert parent["seed"]==model.core.seed and parent.get("accept",True)
    rows=plans()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(checkpoint=a.checkpoint,stage=stage,seed=model.core.seed,digest=fp(a.checkpoint),
         device=a.device,ticks=[long.FRAMES,TOTAL],origins=[COMMAND,QUESTION],supplied="pending",
         os_input=False,usd=0,updates=0,n=2*N)
    ck.record(folder/"settings.json",dict(**meta,sources=ck.source(),at=now()))
    started=time.perf_counter()
    pad=paper.Pad(a.device)
    lines=[x["instruction"] for x in rows]
    screen=long.render(pad,lines,COMMAND)
    assert not torch.equal(*screen.frame.chunk(2))
    assert all(torch.equal(*t.chunk(2)) for t in screen[1:])
    session=paper.Loop(model,pad,screen)
    initial=paper.initial(model,screen)
    before,tape=session.run(screen,initial,long.FRAMES)
    reads=optical(pad,tape,lines)
    roles=binding(model,before.live,[(x["primary"],x["old"]) for x in rows])
    drift=changes(initial.live,before.live)
    evidence=[]
    for i,(x,seen,role) in enumerate(zip(rows,reads,roles,strict=True)):
        ok=bool(seen["read"] and not seen["event"] and role["body"] and
                role["door"] and role["permit"] and not drift[i])
        evidence.append(dict(**x,seen=seen,decision=role,drift=drift[i],good=ok))
    retained=proof(before.live.arm.second)
    print("instructions",sum(r["good"] for r in evidence),len(evidence),flush=True)
    arms=[]
    for which in ARMS:
        record=compare(model,pad,session,before,rows,which)
        assert proof(before.live.arm.second)==retained
        arms.append(record)
        print(which,sum(r["success"] for r in record["items"]),record["items"][0]["output"],flush=True)
    assert arms[0]["screen"]==arms[1]["screen"]
    assert arms[0]["before"]!=arms[1]["before"]
    out=dict(**meta,arms=arms,commands=evidence,frame=proof(screen.frame),
             seconds=time.perf_counter()-started)
    result=summarize(out)
    ck.record(folder/"tint.json",dict(**out,summary=result))
    print(result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    run(p.parse_args())
