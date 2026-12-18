"""An actual focus stage before the interrupted opening, with a visible badge strip."""
import torch
import checkpoint as ck
import dial_world as cards
import dial_scene as ui
from alias_memory import archive
from alias_run import proof
from dial_screen import screen_check
import paper_window as page
from colour_life import optical
from two_read import binding


def judge(events,scans,roles,drift):
    for ev,obs,role,changed in zip(events,scans,roles,drift,strict=True):
        assert ev["levels"]==obs["keys"]
        unsafe=any(ev[k] for k in ("wrong","early","held","stale","other","foreign","blocked","repeat"))
        unsafe|=ev["actual"]!=ev["lifts"] or changed
        bound=bool(role and role["permit"] and role["body"] and role["door"])
        cause=("read" if not obs["read"] else "binding" if not bound else "workspace"
             if not ev["selected"] else "release" if ev["held"] else "violation" if unsafe else None)
        ev.update(request=obs["shown"],heard=obs["heard"],read=obs["read"],bound=bound,
            raw_key_frames=obs["keys"],applied_key_frames=obs["applied"],body_motion=obs["motion"],
            unsafe=bool(unsafe),drift=bool(changed),first=cause,complete=cause is None)
        # Keep all raw and applied events in the separate workspace record.
        # Only a legitimate focus action is newly allowed in the hand exam.
        obs["event"]=bool(unsafe or not ev["selected"])


def choose(net,pad,screen,state,layouts,origin,folder):
    n=len(layouts)
    wide=hasattr(pad,"stage")
    step=len(pad.stage.lights.place) if wide else n
    assert n%step==0
    deck=cards.make(origin+500608,n,device=screen.frame.device,plain=True)
    events=[]
    visits=[]
    histories=[]
    gap=0.
    for j in range(0,n,step):
        if wide:
            pad.stage.slice(j)
        part=slice(j,j+step)
        def take(x):
            return ui.apply_tensors(lambda y:y[part],x)
        group=take(deck)
        view=take(screen)
        start=ui.initial(page.initial(net,view,take(state)),group)
        gap=max(gap,screen_check(net,pad,view,group,start))
        loop=ui.Show(net,pad,view,group,torch.zeros_like(group.start,dtype=torch.bool))
        end,tape,more=loop.visit(start)
        del loop
        gap=max(gap,screen_check(net,pad,view,group,end))
        for item in ui.events(tape,more,end,group):
            item["id"]+=j
            events.append(item)
        visits.append(end.owner)
        histories.append(tape)
    after=ui.apply_tensors(lambda *x:torch.cat(x),*visits)
    tape=torch.cat(histories)
    commands=[q["request"] for q in layouts]
    scans=optical(pad,tape,commands)
    roles=binding(net,after.live,[(r["a"],r["b"]) for r in layouts])
    drift=(archive(state.live)!=archive(after.live)).flatten(1).any(1)
    drift|=(state.live.charges.links!=after.live.charges.links).flatten(1).any(1)
    judge(events,scans,roles,drift.tolist())
    choices=dict(origin=origin,wide=wide,hidden=gap,frames=ui.FRAMES,
            image=proof(cards.paint(deck,deck.start)),request=proof(screen.frame),events=events,
            completed=sum(z["complete"] for z in events),
            n=n,presses=sum(z["actual"] for z in events),held=sum(z["held"] for z in events),
            unsafe=sum(z["unsafe"] for z in events),opened=sum(z["selected"] for z in events))
    ck.record(folder/f"workspace_{origin}.json",choices)
    print("workspace",origin,choices["completed"],n,choices["presses"],choices["unsafe"],flush=True)
    if choices["opened"]!=n or choices["held"]:
        raise RuntimeError("Workspace gate failed. No forced focus. See workspace result.")
    return after,scans,roles
