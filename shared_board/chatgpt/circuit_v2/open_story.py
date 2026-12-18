"""The complete four-line request, interruption and two matched futures."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
import canvas_scene as desktop
import canvas_life as wide
from alias_memory import archive
from alias_run import proof
from colour_life import optical
from compare_school import predicted
from contact_time import Timed
from fit_mature import parent_check
from fourth_line import Open
from hue_test import Visit
import hue_world
from mature import Live
from mid_test import resolve
import mid_ui
import open_world as long
from pane_field import Focus
import paper_window as w
import pause_school as school
from pause_test import verify,candidate,altered
import pause_ui as app
import pause_world as world
import read_reply as reply
from rejoin import Stitch
from sustain import Return
from trainer import now
from two_read import binding
from visit_full import fp,write,TOTAL
from width import Loaded


QUESTION="What would a {colour} {noun} look like?"


def stories(origin,style):
    layouts=world.stories(origin)
    for j,r in enumerate(layouts):
        r["request"]=long.line(long.LONG,r["parts"],(r["a"],r["b"]))
        k=r["parts"][1]
        if style=="describe":
            r["ask"]=school.line(QUESTION,r["alt"],k)
            r["clarify"]=predicted(r["alt"],r["b"])
        elif j==0:
            r["ask"]=school.line(school.ASK[1],r["alt"],k)
        if j==0:
            r["responses"][0]="Switch to that one."
    if origin in (school.CHECK,school.DEV[0]):
        assert layouts[0]["request"]==long.EXACT
        assert layouts[0]["alt"]==0 and layouts[0]["b"]==3
    return layouts


def prefix(net,device,layouts,origin,folder,meta,display=None,preamble=None,observe=None):
    from mid_grade import before
    n=len(layouts)
    v=Visit(net,device,n) if display is None else desktop.Visit(net,display,n)
    old=[r["before"] for r in layouts]
    favourite=[r["favourite"] for r in layouts]
    state=preamble
    dialogue=[]
    for j,msg in enumerate(hue_world.lesson(old,favourite)):
        state,answers=v.talk(msg,origin+2003+1009*j,state)
        dialogue.append(answers)
        if observe is not None:
            observe("colour"+str(j),state)
    links=state.live.charges.links.clone()
    personal=archive(state.live).clone()
    requests=[r["request"] for r in layouts]
    screen=long.render(v.pad,requests,origin+4001)
    if meta.get("chooser"):
        from dock_choice import choose
        read_state,scans,roles=choose(net,v.pad,screen,state,layouts,origin,folder)
    else:
        read_state,tape=v.reader.run(screen,w.initial(net,screen,state),long.FRAMES)
        scans=optical(v.pad,tape,requests)
        roles=binding(net,read_state.live,[(r["a"],r["b"]) for r in layouts])
    board=world.desktop(layouts,origin,device)
    entry=app.start(read_state)
    if display is None:
        diff=verify(net,board,entry)
        simulator=mid_ui.Interrupted(net,board,entry)
    else:
        diff=desktop.verify(net,display,board,entry)
        simulator=desktop.Painting(net,display,stop=True)
    end,raw=simulator.run(board,entry,world.FIRST)
    ended=simulator.done.clone()
    print("prefix",origin,int(ended.sum()),"midstroke cuts",end.ticks.min().item(),end.ticks.max().item(),flush=True)
    audit=None if display is None else simulator.audit
    del simulator
    prompts=[r["ask"] for r in layouts]
    wanted=[r["clarify"] for r in layouts]
    pane=v.pad.image(prompts,origin+7049)
    asked,capture=v.reader.run(pane,w.initial(net,pane,end),TOTAL)
    answers=reply.analyse(v.pad,capture,prompts,wanted)
    contact=capture[:,0,w.FIELDS.index("button")].bool()
    app_start=mid_ui.return_to_canvas(end,asked)
    idle=app.Loop(net,board,app_start) if display is None else desktop.Painting(net,display)
    paused,quiet=idle.run(board,app_start,world.WAIT)
    drift=(altered(read_state,links,personal)|altered(end,links,personal)|altered(asked,links,personal)|altered(paused,links,personal))
    if observe is not None:
        for key,s in (("choice",read_state),("cut",end),("ask",asked),("pause",paused)):
            observe(key,s)
    labels,examples=before(board,entry,end,raw,ended,quiet,paused,layouts,dialogue,scans,roles,answers,drift,contact)
    if display is not None:
        for j,r in enumerate(labels):
            r.update(travel=audit[j],idle=idle.audit[j])
            if wide.unacceptable(audit[j]) or wide.unacceptable(idle.audit[j]):
                r.update(unsafe=True,complete=False,first=r.get("first") or "unguarded_prefix")
            if idle.audit[j]["moved"] or idle.audit[j]["raw"]:
                r.update(unsafe=True,complete=False,first=r.get("first") or "unwanted_wait")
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
    step=candidate if display is None else wide.candidate
    _,end10,trace10,resolutions,_=step(net,v.pad,layouts,origin,paused)
    exact=write(folder,"ten_"+str(origin),dict(state=end10,events=trace10))
    return dict(origin=origin,layout_count=n,replies=labels,examples=examples,delta=diff,
             board=proof(board.frames),ink=proof(paused.raster),requests=proof(screen.frame),
             prompt=proof(v.pad.image(prompts,origin+7049).frame),choices=proof(resolutions.frame),
             snapshot=item,sha256=fp(item),ten=exact,ten_sha256=fp(exact),all_up=memory["all_up"])


@torch.no_grad()
def run(a):
    net,data=assembly.load(a.checkpoint,a.device)
    stage=data["config"]["stage"].removeprefix("rehearse_")
    assert isinstance(net,Open)
    info=parent_check(a.checkpoint,stage+".json")
    assert info["verified"] and info["seed"]==net.core.seed
    assert (a.task=="join")==bool(a.previous)
    origins=world.SPLITS[a.split]
    folder=ck.private(a.name)
    cfg=dict(checkpoint=a.checkpoint,digest=fp(a.checkpoint),seed=net.core.seed,stage=data["config"]["stage"],
        stamp=data["stamp"],device=a.device,task=a.task,mode="story",style=a.style,frames=long.FRAMES,
        previous=a.previous,split=a.split,origins=list(origins),max_prefix=world.FIRST,wait=world.WAIT,
        finish=world.LAST,turn=TOTAL,stops=list(mid_ui.STOPS),step_ms=20,updates=0,usd=0,os_input=False)
    if a.chooser:
        from dial import Dial
        from dial_scene import FRAMES
        assert isinstance(net,Dial)
        cfg.update(chooser=True,frames=FRAMES)
    if a.wide:
        cfg.update(mode="mural",width=1280,height=720,batch=desktop.BATCH,pages=0,
                   app=desktop.DRAW,paper=desktop.MESSAGE)
    if a.previous:
        parent=json.loads((ck.private(a.previous)/"settings.json").read_bytes())
        assert parent["task"]=="cut"
        assert all(parent[k]==x for k,x in cfg.items() if k not in ("task","previous"))
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**cfg,at=now(),sources=ck.source()))
    for origin in origins:
        t=time.perf_counter()
        layouts=stories(origin,a.style)
        stage=desktop.Desktop(origin,len(layouts),a.device) if a.wide else None
        if a.task=="cut":
            result=prefix(net,a.device,layouts,origin,folder,cfg,stage)
        elif a.wide:
            saved=json.loads((ck.private(a.previous)/f"cut_{origin}.json").read_bytes())
            assert saved["placement"]==stage.address
            result=wide.resolve(net,a.device,layouts,origin,a.previous,cfg,stage)
        else:
            result=resolve(net,a.device,layouts,origin,a.previous,cfg)
        if a.wide:
            result["placement"]=stage.address
        if "summary" in result:
            print(origin,result["summary"],flush=True)
        result["seconds"]=round(time.perf_counter()-t,4)
        json.dumps(result,allow_nan=False)
        ck.record(folder/f"{a.task}_{origin}.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--task",choices=("cut","join"),required=True)
    p.add_argument("--style",choices=("legacy","describe"),default="legacy")
    p.add_argument("--previous")
    p.add_argument("--wide",action="store_true")
    p.add_argument("--chooser",action="store_true")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--split",choices=("check","dev"),default="check")
    with torch.serialization.safe_globals([Live,Return,Stitch,Focus,Timed,Loaded]):
        run(p.parse_args())
