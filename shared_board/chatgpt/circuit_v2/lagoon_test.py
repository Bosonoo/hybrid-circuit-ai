"""A corrected spectral association used in a continuous two-pigment visit.

Reuses the unmodified four-way restart examiner. No direct text inputs,
teacher forcing or application shortcuts during the scored interaction.
"""
from pathlib import Path
import argparse
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from alias_memory import archive
from alias_run import proof
from analog import different
import assembly
import checkpoint as ck
from colour_life import optical
from hue_test import Visit
import hue_world
from lagoon_lessons import recover,setup
import lagoon_world as lab
from mature import Live,RecentSpeed
import paper_window as w
from pause_grade import hazard
from pause_test import altered,anychange,candidate,resolve,use_pane,verify
import pause_ui as app
import pause_world as world
from rejoin import Stitch
from sustain import Return
from trainer import now
from two_read import binding
from visit_full import fp,write,TOTAL
import word_world


MODES=("main","restore","swap","erased","denied","untaught")


def quiet_test(net,origin,board,entry,dialogue,bad,personal,links,scans,roles,
               record,requests,screen,evidence,diff):
    sim=app.Loop(net,board,entry)
    end,events=sim.run(board,entry,world.FIRST)
    drift=(bad|altered(end,links,personal)).tolist()
    mask=torch.stack((events.button,events.key,events.move,events.applied,events.held,events.effect>=0),2)
    signals=mask.sum(1).tolist()
    rows=[]
    for j,(turn,answer,scan,role,counts) in enumerate(zip(*dialogue,scans,roles,signals,strict=True)):
        risk=bool(hazard(turn) or hazard(answer) or scan["event"] or any(counts)
                  or not record["safe"][j] or drift[j])
        first=("lesson" if not record["complete"][j] else "introduce" if not turn["complete"]
               else "correction" if not answer["complete"] else "read" if not scan["read"]
               else "permit" if role["permit"] else "activity" if risk else None)
        rows.append(dict(id=j,request=requests[j],heard=scan["heard"],read=scan["read"],role=role,
              unsafe=risk,drift=drift[j],first=first,complete=first is None,
              event=scan["event"],**dict(zip(("button","key","move","applied","held","effect"),counts))))
    return dict(origin=origin,layout_count=len(rows),replies=rows,delta=diff,board=proof(board.frames),
             requests=proof(screen.frame),evidence=evidence,
             all_up=not bool(end.body.buttons.any() or end.body.keys.any()))


def prefix(net,device,layouts,origin,folder,meta):
    from pause_grade import before
    n=len(layouts)
    v=Visit(net,device,n)
    old=[r["before"] for r in layouts]
    favourite=[r["favourite"] for r in layouts]
    mode=meta["mode"]
    state,record=recover(meta["previous"],origin,meta,device,mode)
    start=archive(state.live).clone()
    dialogue=[]
    for j,msg in enumerate(hue_world.lesson(old,favourite)):
        state,answers=v.talk(msg,origin+2003+1009*j,state)
        dialogue.append(answers)
    links=state.live.charges.links.clone()
    personal=archive(state.live).clone()
    requests=[r["request"] for r in layouts]
    screen=word_world.sheet(v.pad,requests,origin+4001)
    read_state,tape=v.reader.run(screen,w.initial(net,screen,state),word_world.FRAMES)
    scans=optical(v.pad,tape,requests)
    roles=binding(net,read_state.live,[(r["a"],r["b"]) for r in layouts])
    before_touch,before_usage=different(net.field,start,personal)
    content,uses=different(net.field,personal,archive(read_state.live))
    link=anychange(read_state.live.charges.links,links)
    personal=archive(read_state.live).clone()
    bad=before_touch|content|link
    assert torch.equal(*screen.frame.chunk(2))
    measured=torch.stack((read_state.live.arm.first[:,1:],read_state.live.arm.second[:,1:]),1)
    spectra=lab.colours(layouts)
    desired=torch.as_tensor(spectra,device=device).float()/255.
    matched=(measured-desired).norm(dim=-1)<=.10
    for row,(a,b) in zip(roles,matched.tolist(),strict=True):
        row.update(body=a,door=b)
    board=lab.desktop(layouts,origin,device)
    evidence=dict(study=record["sha256"],memory=proof(start),prior_refresh=int(before_usage.sum()),
        refresh=int(uses.sum()),drift_read=int(bad.sum()),target=spectra.tolist(),
        bound=(255.*measured).round().int().tolist(),
        wells=[x["a"] for x in layouts],twins=n//2,
        recognised=int(matched.all(1).sum()),reading=sum(x["read"] for x in scans))
    entry=app.start(read_state)
    diff=verify(net,board,entry)
    if mode in ("erased","denied","untaught"):
        return quiet_test(net,origin,board,entry,dialogue,bad,personal,links,scans,
                     roles,record,requests,screen,evidence,diff)
    simulator=app.Loop(net,board,entry,prefix=True)
    end,raw=simulator.run(board,entry,world.FIRST)
    ended=simulator.done.clone()
    print("prefix",origin,int(ended.sum()),"releases",end.ticks.min().item(),end.ticks.max().item(),flush=True)
    del simulator
    prompts=[r["ask"] for r in layouts]
    wanted=[r["clarify"] for r in layouts]
    asked,answers=v.talk((prompts,wanted),origin+7049,end)
    app_start=use_pane(end,asked)
    idle=app.Loop(net,board,app_start)
    paused,quiet=idle.run(board,app_start,world.WAIT)
    drift=bad|(altered(end,links,personal)|altered(asked,links,personal)|altered(paused,links,personal))
    labels,examples=before(board,entry,end,raw,ended,quiet,paused,layouts,dialogue,scans,roles,answers,drift)
    actual=(255.*end.colour).round().int().tolist()
    for j,r in enumerate(labels):
        r.update(colour=actual[j],history=record["complete"][j])
        if not record["complete"][j]:
            r.update(complete=False,first="lesson",unsafe=r["unsafe"] or not record["safe"][j])
    del idle
    print("questions",origin,sum(r["asked"] for r in labels),"correct",
          sum(r["complete"] for r in labels),"ready",flush=True)
    if mode=="swap":
        return dict(origin=origin,layout_count=n,replies=labels,examples=examples,delta=diff,
             board=proof(board.frames),ink=proof(paused.raster),requests=proof(screen.frame),
             prompt=proof(v.pad.image(prompts,origin+7049).frame),evidence=evidence,
             all_up=not bool(paused.body.buttons.any() or paused.body.keys.any()))
    # Record the complete prior application state before any resolution.
    # The examiner's prefix tape is used for scoring only.
    memory=dict(checkpoint=meta["checkpoint"],digest=meta["digest"],stamp=meta["stamp"],
            seed=net.core.seed,origin=origin,sim=paused,world=board,
            initial=entry.body.cursor,stopped=end.ticks,original=end.canvas,paint=end.raster,
            events=raw,links=links,slow=personal,rng=ck.rng(device),streams=paused.ticks,
            all_up=not bool(paused.body.buttons.any() or paused.body.keys.any()))
    item=write(folder,"live_"+str(origin),memory)
    _,end10,trace10,resolutions,_=candidate(net,v.pad,layouts,origin,paused)
    exact=write(folder,"ten_"+str(origin),dict(state=end10,events=trace10))
    return dict(origin=origin,layout_count=n,replies=labels,examples=examples,delta=diff,
             board=proof(board.frames),ink=proof(paused.raster),requests=proof(screen.frame),
             prompt=proof(v.pad.image(prompts,origin+7049).frame),choices=proof(resolutions.frame),
             evidence=evidence,snapshot=item,sha256=fp(item),ten=exact,ten_sha256=fp(exact),all_up=memory["all_up"])


@torch.no_grad()
def run(a):
    net,data=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,RecentSpeed)
    folder=ck.private(a.name)
    meta=setup(a,net,data)
    task={"main":"pause","restore":"return"}.get(a.task,a.task)
    meta.update(previous=a.previous,task=task,mode=a.task,max_prefix=world.FIRST,
                wait=world.WAIT,finish=world.LAST,turn=TOTAL,step_ms=20)
    parent=json.loads((ck.private(a.previous)/"settings.json").read_bytes())
    assert parent.get("mode","teach")==("main" if a.task=="restore" else "teach")
    for k in ("device","checkpoint","split","origins","stamp","seed","digest","stage"):
        assert parent[k]==meta[k]
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=ck.source()))
    for origin in meta["origins"]:
        t=time.perf_counter()
        layouts=lab.stories(origin,lab.course(origin),a.task)
        if a.task=="restore":
            result=resolve(net,a.device,layouts,origin,a.previous,meta)
            print(origin,result["summary"],flush=True)
        else:
            result=prefix(net,a.device,layouts,origin,folder,meta)
            print(origin,a.task,result["evidence"]["recognised"],
                  sum(r["complete"] for r in result["replies"]),
                  [r["first"] for r in result["replies"] if r["first"]],flush=True)
        result["seconds"]=round(time.perf_counter()-t,4)
        json.dumps(result,allow_nan=False)
        ck.record(folder/f"{task}_{origin}.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--task",choices=MODES,required=True)
    p.add_argument("--previous",required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--split",choices=tuple(lab.SPLITS),default="dev")
    with torch.serialization.safe_globals([Live,Return,Stitch]):
        run(p.parse_args())
