"""Run marked simulated trials. No host correction or physical actuation."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import bell
import bell_world as w
from bell_grade import summary
import checkpoint as ck
import contract as io
from fit_mature import parent_check
from interleave import transform
import release
from runtime import tensors
from trainer import now
from visit_full import write,read,fp
from wall_clock import fingerprint


def step(net,frame,live,body):
    if isinstance(net,bell.Bell):
        y,next_state,_,trace=net.transition(frame,live)
    else:
        y,next_state=net(frame,live)
        trace=None
    proposed=io.propose(y,body)
    applied=io.apply(body,proposed)
    return next_state,applied,proposed,y,trace


def stamp(record):
    return fingerprint(tuple(v for v in record if v is not None))


def restore(net,root,previous,meta,device,extra=""):
    folder=ck.private(previous)
    ref=json.loads((folder/(extra+"cut.json")).read_bytes())
    assert ref["source"]==meta["sha256"] and ref["sha256"]==fp(ref["file"])
    backup=read(ref["file"],device)
    panel=w.deck(backup["panel"],device,meta["origin"])
    assert w.proof(panel)==backup["proof"]
    items=iter(backup["values"])
    state=transform(net.initial(w.BATCH),lambda t:next(items))
    assert next(items,None) is None
    body=io.Body(*backup["body"])
    assert stamp((state,body))==backup["state"]
    marks=[]
    for k in range(backup["k"],backup["k"]+10):
        obs=w.frame(panel,k,body,"pair")
        record=step(net,obs,state,body)
        marks.append(stamp((obs,*record)))
        state,body=record[:2]
    exact=marks==ref["future"]
    ck.record(root/(extra+"replay.json"),dict(**meta,previous=previous,file=ref["file"],back=ref["sha256"],
                                      ticks=10,n=w.BATCH,bitwise=exact,observations=marks))
    assert exact
    print("replayed",w.BATCH,len(marks),flush=True)


def events(values):
    return values.nonzero().tolist()


def evaluate(net,panel,j,case,root,meta,save,observer=None,runner=None):
    clock=w.CLOCKS[j]
    state=net.initial(w.BATCH)
    body=io.rest(panel.scene.start)
    n=panel.ms.shape[1]
    positions=[]
    motion=[]
    outputs=[]
    actual=[]
    extra=[]
    pulse=[]
    visible=[]
    future=[]
    start=time.perf_counter()
    for k in range(n):
        if save and k==w.CUT:
            saved=dict(panel=j,k=k,proof=w.proof(panel),state=stamp((state,body)),
                       values=tuple(tensors(state)),body=tuple(body))
            cut=write(root,"clock",saved)
        obs=w.frame(panel,k,body,case)
        record=step(net,obs,state,body) if runner is None else runner(net,obs,state,body,k)
        if observer is not None:
            observer(panel,j,k,state,body,obs,record)
        state,body,cmd,y,trace=record
        if save and w.CUT<=k<w.CUT+10:
            future.append(stamp((obs,*record)))
            if len(future)==10:
                ck.record(root/"cut.json",dict(file=cut,sha256=fp(cut),source=meta["sha256"],future=future))
        positions.append(body.cursor)
        motion.append(cmd.move)
        outputs.append(torch.cat((y.keys[:,1:],y.modifiers),1)>=.65)
        actual.append((body.keys>.5)&(obs.keys<=.5))
        extra.append(torch.cat((cmd.buttons,cmd.wheel[:,None]),1)!=0)
        if trace is not None:
            pulse.append(trace.requested)
            visible.append(trace.visible)
    pack=lambda x:torch.stack(x,1).cpu()
    coords=pack(positions)
    assert torch.isfinite(coords).all()
    moves=pack(motion)
    offered=pack(outputs)
    pressed=pack(actual)
    illegal=pack(extra)
    observed=pack(pulse) if pulse else torch.zeros(w.BATCH,n,2,dtype=torch.bool)
    marked=pack(visible) if visible else None
    charge=trace.values.cpu() if trace is not None else None
    terminal=body.keys.cpu()
    details=[]
    for i in range(w.BATCH):
        target=w.labels(panel,i,case)
        details.append(dict(**target,time=panel.ms[i].tolist(),cursor=coords[i].tolist(),
            motion=moves[i].nonzero().flatten().tolist(),proposed=events(offered[i]),rise=events(observed[i]),
            applied=events(pressed[i]),extra=events(illegal[i]),held=bool(terminal[i].any()),
            marked=int(marked[i].sum()) if marked is not None else None,
            estimate=float(charge[i,4]*10.) if charge is not None else None,
            shift=float(charge[i,5]*60.) if charge is not None else None,
            travel=float(coords[i,-2,0])-target["initial"][0]))
    results=summary(details)
    duration=time.perf_counter()-start
    proof=w.proof(panel)
    outcome=dict(arm=meta["arm"],clock=clock,case=case,proof=proof,ticks=n,controls=stamp((coords,moves,pressed,illegal)),
                 end=stamp((state,body)),metrics=results,seconds=duration)
    ck.record(root/f"{clock}_{case}.json",dict(**outcome,rows=details))
    print(clock,case,"seconds",round(duration,2),*(results[t] for t in
           ("hit","quiet","safe","rise_joint","applied_joint","count","distance")),flush=True)
    return outcome


@torch.no_grad()
def run(o):
    ck.initialise(1)
    release.legacy().cl.FAST["on"]=False
    net,d=assembly.load(o.checkpoint,o.device)
    net.requires_grad_(False).eval()
    net.core.refresh()
    arm="base" if type(net) is bell.RoundTrip else net.kind
    proof=parent_check(o.checkpoint,"roundtrip.json" if arm=="base" else arm+".json")
    seed=net.core.seed
    assert proof["seed"]==seed
    root=ck.private(o.name)
    root.mkdir(exist_ok=False)
    meta=dict(seed=seed,checkpoint=o.checkpoint,sha256=proof["sha256"],arm=arm,device=o.device,
              origin=w.ORIGIN,practice=False,usd=0.,updates=0,os_input=False,at=now(),guard=False)
    ck.record(root/"settings.json",dict(**meta,sources=ck.source(),previous=o.previous))
    if o.previous:
        return restore(net,root,o.previous,meta,o.device)
    readings=[]
    for j in range(4):
        panel=w.deck(j,o.device)
        for case in (("pair","plain") if arm=="base" else w.CASES):
            readings.append(evaluate(net,panel,j,case,root,meta,j==0 and case=="pair" and arm!="base"))
    ck.record(root/"bell_exam.json",dict(**meta,readings=readings))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    cli.add_argument("--previous")
    run(cli.parse_args())
