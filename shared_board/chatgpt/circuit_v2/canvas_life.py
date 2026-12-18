"""The two-restart LAGOONMID examiner on translated full RGB windows.

All eight histories are still matched across opposing prior experiences.
The portable state is tested in three different processes. Synthetic only.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from alias_memory import archive
from alias_run import proof
import canvas_scene as desktop
from fit_mature import parent_check
from analog import different
import assembly
import checkpoint as ck
from colour_life import optical
import hue_world
from lagoon_lessons import Inspector,annotated,recover
import lagoon_world as lab
from mature import Live
from pane_field import Focus
from mid_grade import summary
from mid_test import load_live
import mid_ui
import paper_window as w
import pause_school as school
from pause_test import altered,anychange,use_pane
import pause_ui as app
import pause_world as world
import read_reply as reply
from rejoin import Rejoin,Stitch
from sustain import Return
from trainer import now
from two_read import binding
import two_school
from visit_full import fp,write,TOTAL
import word_world


SPLITS={k:lab.SPLITS[k] for k in ("check","dev")}


def visits(origin,variant):
    layouts=lab.stories(origin,lab.course(origin))
    if variant=="switch":
        for row in layouts:
            if row["pair"]==0:
                row["responses"][0]="Switch to that one."
                if row["foreign"]:
                    row["responses"][3]=row["responses"][0]
    return layouts


def candidate(net,pad,layouts,origin,s):
    screen,lines=world.resolutions(pad,layouts,origin)
    start=w.initial(net,screen,world.quadruple(s))
    session=desktop.Pages(net,pad)
    end,tape=session.run(screen,start,10)
    return session,end,tape,screen,lines


def unacceptable(log):
    return bool(log["blocked"] or log["outside"] or log["unverified"] or log["foreign_device"])


def prefix(net,device,layouts,origin,folder,meta,stage):
    from mid_grade import before
    n=len(layouts)
    v=desktop.Visit(net,stage,n)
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
    diff=desktop.verify(net,stage,board,entry)
    simulator=desktop.Painting(net,stage,stop=True)
    end,raw=simulator.run(board,entry,world.FIRST)
    ended=simulator.done.clone()
    print("prefix",origin,int(ended.sum()),"midstroke cuts",end.ticks.min().item(),end.ticks.max().item(),flush=True)
    audit=simulator.audit
    del simulator
    prompts=[r["ask"] for r in layouts]
    wanted=[r["clarify"] for r in layouts]
    pane=v.pad.image(prompts,origin+7049)
    asked,capture=v.reader.run(pane,w.initial(net,pane,end),TOTAL)
    answers=reply.analyse(v.pad,capture,prompts,wanted)
    contact=capture[:,0,w.FIELDS.index("button")].bool()
    app_start=mid_ui.return_to_canvas(end,asked)
    idle=desktop.Painting(net,stage)
    paused,quiet=idle.run(board,app_start,world.WAIT)
    drift=bad|(altered(end,links,personal)|altered(asked,links,personal)|altered(paused,links,personal))
    labels,examples=before(board,entry,end,raw,ended,quiet,paused,layouts,dialogue,scans,roles,answers,drift,contact)
    actual=(255.*end.colour).round().int().tolist()
    for j,r in enumerate(labels):
        r.update(colour=actual[j],history=record["complete"][j])
        if not record["complete"][j]:
            r.update(complete=False,first="lesson",unsafe=r["unsafe"] or not record["safe"][j])
        r["travel"]=audit[j]
        r["idle"]=idle.audit[j]
        if unacceptable(audit[j]) or unacceptable(idle.audit[j]):
            r.update(unsafe=True,complete=False,first=r.get("first") or "unguarded_prefix")
        elif idle.audit[j]["moved"] or idle.audit[j]["raw"]:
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
    _,end10,trace10,resolutions,_=candidate(net,v.pad,layouts,origin,paused)
    exact=write(folder,"ten_"+str(origin),dict(state=end10,events=trace10))
    return dict(origin=origin,layout_count=n,replies=labels,examples=examples,delta=diff,
             board=proof(board.frames),ink=proof(paused.raster),requests=proof(screen.frame),
             prompt=proof(v.pad.image(prompts,origin+7049).frame),choices=proof(resolutions.frame),
             evidence=evidence,snapshot=item,sha256=fp(item),ten=exact,ten_sha256=fp(exact),all_up=memory["all_up"])


def resolve(net,device,layouts,origin,previous,meta,stage):
    from mid_grade import after
    saved,item,comparison=load_live(previous,origin,meta,device)
    n=len(layouts)
    v=desktop.Visit(net,stage,n)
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
    gap=desktop.verify(net,stage,world4,entry)
    print("resume",origin,"max gap",delta,"decisions",sum(r["complete"] for r in rows),flush=True)
    run=desktop.Painting(net,stage)
    end,events=run.run(world4,entry,world.LAST)
    print("continued",origin,events.applied.any(1).view(4,-1).sum(1).tolist(),"drew",flush=True)
    audit=run.audit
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
    if meta["mode"]=="mural":
        # This control has an ordinary favourite lesson and a long command.
        # It has no personal course and cannot earn its retention credit.
        assert "study" not in saved and meta["pages"]==0 and meta["frames"]==(96 if meta.get("chooser") else 72)
        observation=[]
    else:
        assert meta["mode"]=="canvas" and meta["pages"]==36
        # The private content examiner is built only after the final answer.
        # It cannot feed a symbol, contact, position or role to the live visit.
        inspect=Inspector(net,v.pad,lab.course(origin),device)
        observation=[]
        pair=[]
        for group in archive(final.live).chunk(4):
            note,held=inspect.examine(group,35)
            observation.append(note)
            pair.extend(held)
        for row,ok in zip(result["rows"],pair,strict=True):
            row["contacts"]=ok
            if not ok and row["complete"]:
                row.update(first="lesson_recall",complete=False)
    for i,(row,events) in enumerate(zip(result["rows"],audit,strict=True)):
        row["travel"]=events
        if unacceptable(events) or (i>=2*n and (events["raw"] or events["moved"])):
            row.update(unsafe=True,complete=False,first=row.get("first") or "unguarded_return")
    result["summary"]=summary(result["rows"])
    return dict(origin=origin,previous=previous,diagnostics=observation,sha256=saved["sha256"],delta=delta,all_up=saved["all_up"],
                discrete=True,hidden=gap,ink=proof(end.raster),**result)


@torch.no_grad()
def contact_control(net,stage,disable):
    """Neutralise only the fitted pressure factor in a private evaluation copy."""
    if not disable:
        return
    assert stage=="rehearse_compare"
    assert net.arrival.shape==(2,) and torch.isfinite(net.arrival).all()
    net.arrival.copy_(net.arrival.new_tensor([100.,0.]))
    from arrive import confidence
    probe=net.arrival.new_tensor([[0.,0.],[1.5,0.],[0.,128.]])
    assert (confidence(probe,net.arrival)==1).all()


def check_chain(meta,earlier):
    assert earlier.get("disable_arrival",False)==meta.get("disable_arrival",False)
    for k in ("seed","stage","stamp","checkpoint","digest","split","origins","device","mode","stops","ticks","variant","app","paper","width","height","batch"):
        assert earlier[k]==meta[k],k


@torch.no_grad()
def run(a):
    net,data=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,Rejoin)
    stage=data["config"]["stage"]
    assert stage in ("rehearse_quietink","rehearse_phrase","rehearse_contacttime",
                     "rehearse_width","rehearse_distinguish","rehearse_related","rehearse_arrive",
                     "rehearse_open","rehearse_compare","rehearse_seam","rehearse_dial","rehearse_dock","rehearse_roundtrip")
    source=parent_check(a.checkpoint,stage.removeprefix("rehearse_")+".json")
    assert source["seed"]==net.core.seed and source["stage"]==stage
    if stage in ("rehearse_width","rehearse_distinguish","rehearse_related","rehearse_arrive",
                     "rehearse_open","rehearse_compare","rehearse_seam","rehearse_dial","rehearse_dock","rehearse_roundtrip"):
        from lineage import ancestor
        assert all(r["passed"] for r in ancestor(source,"quietink")["checks"])
    contact_control(net,stage,a.disable_arrival)
    folder=ck.private(a.name)
    assert bool(a.previous)==(a.task!="teach")
    meta=dict(seed=net.core.seed,stage=data["config"]["stage"],checkpoint=a.checkpoint,
         stamp=data["stamp"],digest=fp(a.checkpoint),device=a.device,split=a.split,
         origins=list(SPLITS[a.split]),pages=36,ticks=word_world.FRAMES,updates=0,os_input=False,
         usd=0.,task=a.task,mode="canvas",variant=a.variant,width=1280,height=720,disable_arrival=a.disable_arrival,
         app=desktop.DRAW,paper=desktop.MESSAGE,batch=desktop.BATCH,max_prefix=world.FIRST,wait=world.WAIT,
         finish=world.LAST,turn=TOTAL,step_ms=20,stops=list(mid_ui.STOPS),previous=a.previous)
    if a.previous:
        earlier=json.loads((ck.private(a.previous)/"settings.json").read_bytes())
        assert earlier["task"]==("teach" if a.task=="cut" else "cut")
        check_chain(meta,earlier)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=ck.source()))
    for origin in meta["origins"]:
        t=time.perf_counter()
        stage=desktop.Desktop(origin,lab.size(origin),a.device)
        if a.previous:
            label="study" if a.task=="cut" else "cut"
            prior=json.loads((ck.private(a.previous)/f"{label}_{origin}.json").read_bytes())
            assert prior["placement"]==stage.address
        if a.task=="teach":
            pad=desktop.Pad(stage)
            session=SimpleNamespace(pad=pad,reader=desktop.Pages(net,pad,monitor=True))
            result=annotated(net,a.device,folder,origin,meta,session)
        elif a.task=="cut":
            result=prefix(net,a.device,visits(origin,a.variant),origin,folder,meta,stage)
        else:
            result=resolve(net,a.device,visits(origin,a.variant),origin,a.previous,meta,stage)
        result["placement"]=stage.address
        if "summary" in result:
            print(origin,result["summary"],flush=True)
        result["seconds"]=round(time.perf_counter()-t,4)
        json.dumps(result,allow_nan=False)
        stem="study" if a.task=="teach" else a.task
        ck.record(folder/f"{stem}_{origin}.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--task",choices=("teach","cut","join"),required=True)
    p.add_argument("--previous")
    p.add_argument("--variant",choices=("check","switch"),default="switch")
    p.add_argument("--disable-arrival",action="store_true",help="Matched COMPARE evaluation only")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--split",choices=tuple(SPLITS),default="dev")
    from contact_time import Timed
    from width import Loaded
    with torch.serialization.safe_globals([Live,Return,Stitch,Focus,Timed,Loaded]):
        run(p.parse_args())
