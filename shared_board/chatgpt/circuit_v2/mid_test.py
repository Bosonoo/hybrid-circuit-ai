"""Reread visible permission after a real mid-stroke suspension.

The simulation and feedback path match pause_test except for the time
of the interruption and an explicit audit of the first focus-loss tick.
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
import assembly
import checkpoint as ck
from colour_life import optical
from hue_test import Visit
import hue_world
import paper_window as w
import pause_school as school
import pause_ui as app
import pause_world as world
from pending import Pending,Pause,State
import read_reply as reply
from recital import Talk
from trainer import now
from two_paint import Active,Arm
from two_read import binding
from visit_full import fp,read,write,TOTAL
from witness import Witness
import word_world


from mature import Live
from sustain import Return
import mid_ui
from pause_test import verify,candidate,use_pane,altered,anychange


def prefix(net,device,layouts,origin,folder,meta):
    from mid_grade import before
    n=len(layouts)
    v=Visit(net,device,n)
    old=[r["before"] for r in layouts]
    favourite=[r["favourite"] for r in layouts]
    state=None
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
    board=world.desktop(layouts,origin,device)
    entry=app.start(read_state)
    diff=verify(net,board,entry)
    simulator=mid_ui.Interrupted(net,board,entry)
    end,raw=simulator.run(board,entry,world.FIRST)
    ended=simulator.done.clone()
    print("prefix",origin,int(ended.sum()),"midstroke cuts",end.ticks.min().item(),end.ticks.max().item(),flush=True)
    del simulator
    prompts=[r["ask"] for r in layouts]
    wanted=[r["clarify"] for r in layouts]
    pane=v.pad.image(prompts,origin+7049)
    asked,capture=v.reader.run(pane,w.initial(net,pane,end),TOTAL)
    answers=reply.analyse(v.pad,capture,prompts,wanted)
    contact=capture[:,0,w.FIELDS.index("button")].bool()
    app_start=mid_ui.return_to_canvas(end,asked)
    idle=app.Loop(net,board,app_start)
    paused,quiet=idle.run(board,app_start,world.WAIT)
    drift=(altered(end,links,personal)|altered(asked,links,personal)|altered(paused,links,personal))
    labels,examples=before(board,entry,end,raw,ended,quiet,paused,layouts,dialogue,scans,roles,answers,drift,contact)
    del idle
    print("questions",origin,sum(r["asked"] for r in labels),"correct",
          sum(r["complete"] for r in labels),"ready",flush=True)
    # Record the complete prior application state before any resolution.
    # The examiner's prefix tape is used for scoring only.
    memory=dict(cut_body=end.body,checkpoint=meta["checkpoint"],digest=meta["digest"],stamp=meta["stamp"],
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
             snapshot=item,sha256=fp(item),ten=exact,ten_sha256=fp(exact),all_up=memory["all_up"])


def load_live(previous,origin,meta,device):
    d=json.loads((ck.private(previous)/f"cut_{origin}.json").read_bytes())
    assert d["origin"]==origin
    for tag,sha in (("snapshot","sha256"),("ten","ten_sha256")):
        path=d[tag]
        assert ck.locate(path).parent==ck.private(previous) and fp(path)==d[sha]
    with torch.serialization.safe_globals([State,Pause,Talk,Active,Arm,app.State,app.Board,app.Events,Live,Return]):
        s=read(d["snapshot"],device)
        comparison=read(d["ten"],device)
    for k in ("checkpoint","digest","seed","stamp"):
        assert s[k]==meta[k],k
    assert d["board"]==proof(s["world"].frames) and s["origin"]==origin
    assert torch.equal(s["streams"],s["sim"].ticks)
    assert torch.equal(s["cut_body"].cursor,s["sim"].body.cursor)
    assert d["all_up"] and proof(s["sim"].raster)==d["ink"]
    assert (not bool(s["sim"].body.buttons.any() or s["sim"].body.keys.any()))==d["all_up"]
    ck.restore(s["rng"],device)
    return d,s,comparison


def resolve(net,device,layouts,origin,previous,meta):
    from mid_grade import after
    saved,item,comparison=load_live(previous,origin,meta,device)
    n=len(layouts)
    v=Visit(net,device,n)
    v.reader,at10,trace,screen,lines=candidate(net,v.pad,layouts,origin,item["sim"])
    assert saved["choices"]==proof(screen.frame)
    delta=ck.differences(dict(state=at10,events=trace),comparison)
    assert delta<=1.e-6 and torch.equal(at10.body.keys,comparison["state"].body.keys)
    assert torch.equal(trace[:,:,12:],comparison["events"][:,:,12:])
    state,tail=v.reader.run(screen,at10,TOTAL-10)
    history=torch.cat((trace,tail),1)
    rows=reply.analyse(v.pad,history,lines,[""]*len(lines))
    foreign=reply.analyse(v.pad,history,lines,[""]*len(lines),negative=True)
    for i,r in enumerate(layouts):
        if r["foreign"]:
            rows[3*n+i]=foreign[3*n+i]
    entry=use_pane(world.quadruple(item["sim"]),state)
    world4=world.quadruple(item["world"])
    gap=verify(net,world4,entry)
    print("resume",origin,"max gap",delta,"decisions",sum(r["complete"] for r in rows),flush=True)
    run=app.Loop(net,world4,entry)
    end,events=run.run(world4,entry,world.LAST)
    print("continued",origin,events.applied.any(1).view(4,-1).sum(1).tolist(),"drew",flush=True)
    del run
    # Additional questions use only the two active lanes. To keep batch
    # dynamics identical all lanes run, without privileged masking.
    queries=[r["report"] for r in layouts]*4
    wanted=[school.answer(1,int(r[k])) for k in ("alt","b") for r in layouts]+[""]*(2*n)
    report,answers=v.talk((queries,wanted),origin+14209,end)
    favourite=[r["favourite"] for r in layouts]*4
    final,recall=v.talk(hue_world.recall(favourite),origin+18233,report)
    links=world.quadruple(item["links"])
    personal=world.quadruple(item["slow"])
    drift=altered(state,links,personal)|altered(end,links,personal)|anychange(archive(final.live),personal)
    result=after(world4,item,layouts,saved,entry,end,events,rows,answers,recall,drift)
    return dict(origin=origin,previous=previous,sha256=saved["sha256"],delta=delta,all_up=saved["all_up"],
                discrete=True,hidden=gap,ink=proof(end.raster),**result)


@torch.no_grad()
def run(a):
    net,data=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,Witness) and hasattr(net,"sentence")
    origins=world.SPLITS[a.split]
    assert (a.task=="join")==bool(a.previous)
    if a.previous:
        parent=json.loads((ck.private(a.previous)/"settings.json").read_bytes())
        assert parent["task"]=="cut" and parent["split"]==a.split
        assert parent["checkpoint"]==a.checkpoint and parent["stops"]==list(mid_ui.STOPS)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(checkpoint=a.checkpoint,digest=fp(a.checkpoint),seed=net.core.seed,
         stage=data["config"]["stage"],stamp=data["stamp"],device=a.device,task=a.task,
         previous=a.previous,split=a.split,origins=origins,max_prefix=world.FIRST,wait=world.WAIT,
         finish=world.LAST,turn=TOTAL,stops=list(mid_ui.STOPS),step_ms=20,usd=0,os_input=False)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=ck.source()))
    for origin in origins:
        t=time.perf_counter()
        layouts=world.stories(origin)
        if a.task=="cut":
            result=prefix(net,a.device,layouts,origin,folder,info)
        else:
            result=resolve(net,a.device,layouts,origin,a.previous,info)
            print(origin,result["summary"],flush=True)
        result["seconds"]=round(time.perf_counter()-t,4)
        json.dumps(result,allow_nan=False)
        ck.record(folder/f"{a.task}_{origin}.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--task",choices=("cut","join"),required=True)
    p.add_argument("--previous")
    p.add_argument("--device",default="cuda")
    p.add_argument("--split",choices=tuple(world.SPLITS),default="dev")
    run(p.parse_args())
