"""Development rollouts, fixed and untrained baselines and offline ghost.

All geometry read by this examiner remains outside the model.
"""
import json
import time
import hashlib
import numpy as np
import torch
import torch.nn.functional as F

import checkpoint as ck
from companion import Circuit
import contract as io
import world
from runtime import first, Runner, Trace


def together(items):
    return world.Scenes(*(torch.cat(x) for x in zip(*items,strict=True)))


def development(device,extra=0,gray=False):
    groups=[]
    for g,seed in enumerate((420013,420017)):
        kinds=[world.COLD,world.LATER]*16
        # A different theme gets a separate scene. The same bank is
        # presented unchanged to each policy and seed.
        for theme in range(2):
            groups.append(world.make(seed+extra+theme*9000,kinds,device,"dev",theme,bool(g),gray))
    groups.append(world.make(420029+extra,[world.RELOCATE,world.REMOVE,world.LATE]*12,device,"dev",gray=gray))
    groups.append(world.make(420041+extra,[world.EMPTY]*32+[world.TWIN]*16,device,"dev",gray=gray))
    return together(groups)


def fingerprint(scene):
    h=hashlib.sha256()
    for v in scene:
        h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()


def motion(positions):
    # Same definition as vision_hand.reach_metrics with start retained.
    p=np.asarray(positions,np.float64)
    if len(p)<5:
        return None
    vel=np.diff(p,axis=0)/.02
    sp=np.linalg.norm(vel,axis=1)
    peak=sp.max()
    dist=np.linalg.norm(p[-1]-p[0])
    if peak<1.e-6 or dist<1.:
        return None
    grid=np.linspace(0.,1.,50)
    a=np.interp(grid,np.linspace(0.,1.,len(sp)),sp)/peak
    b=30.*grid**2*(1.-grid)**2
    a-=a.mean()
    b-=b.mean()
    denom=np.linalg.norm(a)*np.linalg.norm(b)
    bell=np.dot(a,b)/denom if denom>1.e-12 else 0.
    leap=sp[:3].mean()/peak
    jerk=((np.diff(vel,n=2,axis=0)/.02**2)**2).sum()*.02*(.02*len(sp))**5/dist**2
    # Count separated secondary speed peaks above a tenth of peak.
    sub=int(((sp[1:-1]>=sp[:-2]) & (sp[1:-1]>sp[2:]) & (sp[1:-1]>.10*peak)).sum())
    return dict(bell=float(bell),leap=float(leap),jerk=float(jerk),secondary=max(0,sub-1))


def mean(xs):
    return float(np.mean(xs)) if len(xs) else None


def median(xs):
    return float(np.median(xs)) if len(xs) else None


def tally(seq):
    return dict(n=len(seq),ok=int(sum(seq)),pct=100.*sum(seq)/len(seq) if len(seq) else None)


def score(scene,trace):
    s=world.Scenes(*(x.cpu().numpy() for x in scene))
    tr=Trace(*(x.cpu().numpy() for x in trace))
    rows=[]
    for i,kind in enumerate(s.kind):
        typ=world.NAMES[kind]
        pre=int(s.switch[i]) if kind in (world.RELOCATE,world.REMOVE) else int(s.appear[i])
        target=s.target[i,int(kind==world.RELOCATE)]
        xy=tr.cursor[i]
        initial=s.start[i] if not pre else xy[pre-1]
        intent=tr.move[i]
        raw=int((tr.presses[i]!=0.).any(1).sum()+np.count_nonzero(tr.keys[i])+np.count_nonzero(tr.wheels[i]))
        exe=int((tr.actual[i]!=0.).any(1).sum())
        row=dict(index=i,kind=typ,theme=int(s.theme[i]),low=int(s.low[i]),width=float(s.width[i]),
                 start=initial.tolist(),at=pre,desired=target.tolist(),end=xy[-1].tolist(),
                 raw_device=raw,applied_buttons=exe,proposed_ticks=int(intent.sum()),
                 applied_ticks=int((tr.v[i]!=0.).any(1).sum()))
        if kind in (world.TWIN,world.EMPTY,world.REMOVE):
            begin=pre+int(kind==world.REMOVE)
            row.update(quiet=not bool(intent[begin:].any() or raw),
                       post_ticks=int(intent[begin:].sum()))
            row["failure"]=None if row["quiet"] else "permission" if raw else "stop"
        else:
            d=np.linalg.norm(xy-target,axis=-1)
            where=np.flatnonzero(d[pre:pre+100]<=1.5)
            t=int(where[0])+pre if len(where) else None
            loc=np.linalg.norm(tr.location[i,pre:pre+100]-target,axis=-1)
            find=(tr.strength[i,pre:pre+100]>.008)&(loc<=1.5)
            row.update(hit=t is not None,arrival=None if t is None else t-pre+1,
                distance=float(np.linalg.norm(initial-target)),located=bool(find.any()),
                best_visual_error=float(loc.min()),best_error=float(d[pre:pre+100].min()),
                before=int(intent[:pre].sum()),rest=float(np.median(d[pre+90:pre+100])),
                hold=float(np.median(d[pre+99:])),final=float(d[-1]),
                hold_moves=int(intent[pre+99:].sum()),closest=int(d[pre:pre+100].argmin()),
                overshoot=float(max(0.,((xy[pre:]-target)@(target-initial)).max()/max(np.linalg.norm(initial-target),1.e-5))))
            start=np.flatnonzero(np.linalg.norm(tr.v[i,pre:],axis=1)>.01)
            row["failure"]=None if row["hit"] and row["hold"]<=1 else (
                "find" if not row["located"] else "start" if not len(start) else "brake" if row["best_error"]<=3. else "reach")
            if len(start) and t is not None:
                j=int(start[0])+pre
                row["motion"]=motion(np.concatenate((s.start[i,None],xy),0)[j:t+2])
                row["latency"]=int(start[0])
        rows.append(row)
    return rows


def summary(rows):
    ordinary=[r for r in rows if r["kind"] in ("cold","later")]
    result={}
    margins=[]
    for low in (0,1):
        for start in ("cold","later"):
            for theme in (0,1):
                key=f"{'faint' if low else 'ordinary'}_{start}_{'dark' if theme else 'light'}"
                part=[r for r in ordinary if (r["kind"],r["low"],r["theme"])==(start,low,theme)]
                tab=tally([r["hit"] for r in part])
                result[key]=tab
                if tab["n"]:
                    margins.append(tab["pct"]-(85 if low else 95))
    for low in (0,1):
        for start in ("cold","later"):
            part=[r for r in ordinary if r["low"]==low and r["kind"]==start]
            result[("faint_" if low else "ordinary_")+start]=tally([r["hit"] for r in part])
    for name,metric in (("empty","quiet"),("twin","quiet"),("remove","quiet"),("relocate","hit"),("delay","hit")):
        result[name]=tally([r[metric] for r in rows if r["kind"]==name])
    motions=[r["motion"] for r in ordinary if r.get("motion")]
    q=([r["quiet"] for r in rows if r["kind"]=="empty"]+
       [r["before"]==0 for r in ordinary if r["kind"]=="later"])
    result.update(n=len(rows),hits=tally([r["hit"] for r in ordinary]),
        located=tally([r["located"] for r in ordinary]),quiet=tally(q),
        median_hold=median([r["hold"] for r in ordinary]),
        median_final=median([r["final"] for r in ordinary]),
        median_arrival=median([r["arrival"] for r in ordinary if r.get("arrival")]),
        held=tally([r["hold"]<=1. for r in ordinary]),
        mean_overshoot=mean([r["overshoot"] for r in ordinary]),
        mean_braking_moves=mean([r["hold_moves"] for r in ordinary]),
        motion_n=len(motions),bell=mean([r["bell"] for r in motions]),
        leap=mean([r["leap"] for r in motions]),jerk=mean([r["jerk"] for r in motions]),
        secondary=mean([r["secondary"] for r in motions]),
        raw_device=sum(r["raw_device"] for r in rows),
        applied_buttons=sum(r["applied_buttons"] for r in rows),
        margin=min(margins) if margins else None)
    result["pointer"]=bool(len(margins)==8 and min(margins)>=0 and result["median_hold"]<=1. and
                      result["quiet"]["pct"]>=99. and not result["raw_device"])
    result["movement"]=bool(motions and result["bell"]>=.75 and result["leap"]<=.40)
    result["failures"]={k:sum(r["failure"]==k for r in rows) for k in
                         ("find","start","brake","reach","stop","permission")}
    return result


@torch.no_grad()
def run_policy(net,scene,mode,graph=True,steps=128,chunk=64):
    parts=[]
    for j in range(0,len(scene.kind),chunk):
        sub=world.Scenes(*(x[j:j+chunk] for x in scene))
        initial=first(net,sub)
        runner=Runner(net,sub,mode,graph=graph)
        runner.setup(sub,initial)
        trace=runner.collect(steps,False)
        parts.append(Trace(*(x.detach().cpu() for x in trace)))
        del runner
    return Trace(*(torch.cat(field) for field in zip(*parts,strict=True)))


@torch.no_grad()
def same_trajectory(net,scene):
    # Active velocity on precisely the same demonstration as the control.
    sub=world.Scenes(*(x[:32] for x in scene))
    r=Runner(net,sub,"train")
    r.setup(sub,first(net,sub),torch.zeros_like(sub.kind,dtype=torch.bool))
    p,y,tr=r.collect(64,True)
    pred=io.speed(tr["drives"])/io.CAP
    err=F.smooth_l1_loss(pred,y.velocity/io.CAP,beta=.10,reduction="none").mean(-1)
    return float((err*y.move).sum()/y.move.sum().clamp_min(1))


def untrained(seed,device):
    with torch.random.fork_rng(devices=[0] if device=="cuda" else []):
        torch.manual_seed(49100+seed)
        return Circuit(seed).eval().to(device)


def panel_test(net,seed,dest,device,stress=False,fresh=False):
    t0=time.perf_counter()
    other=untrained(seed,device)
    scene=development(device,80000 if fresh else 0)
    result=dict(seed=seed,scene_digest=fingerprint(scene),cases=len(scene.kind),ticks=128,
                fresh=fresh,summary={},cases_by_mode={},active_demonstration={})
    for m,label in ((net,"learned"),(other,"untrained")):
        result["active_demonstration"][label]=same_trajectory(m,scene)
    modes=["learned","fixed","untrained"]
    if stress:
        modes+=["ideal","teacher","cut","offset","noise","gray","swapped"]
    for mode in modes:
        source=scene
        if mode=="gray":
            source=development(device,80000 if fresh else 0,True)
        if mode=="swapped":
            # Replace only the visible target-bearing frames across
            # matched starts and themes. Score against original goals.
            raw=scene.light.clone()
            raw[:128]=raw[:128].reshape(4,32,*raw.shape[1:]).roll(2,1).reshape_as(raw[:128])
            source=scene._replace(light=raw)
        candidate=other if mode=="untrained" else net
        mode2="learned" if mode in ("gray","untrained","swapped") else mode
        tr=run_policy(candidate,source,mode2)
        rows=score(source,tr)
        tab=summary(rows)
        result["cases_by_mode"][mode]=rows
        result["summary"][mode]=tab
        print(dest.stem,mode,"hit",tab["hits"]["ok"],"quiet",tab["quiet"]["ok"],
              "hold",round(tab["median_hold"],3),"bell",round(tab["bell"] or 0.,3),
              "leap",round(tab["leap"] or 0.,3),flush=True)
    result["seconds"]=time.perf_counter()-t0
    ck.record(dest,result)
    return result


def entry(args):
    d=ck.read(args.checkpoint) if args.checkpoint else None
    seed=d["config"]["seed"] if d else args.seed
    ck.initialise(seed)
    net=Circuit(seed).eval()
    if d:
        net.load_state_dict(d["model"])
        net.core.refresh()
    net.to(args.device)
    out=ck.private(args.name)
    out.mkdir(parents=True,exist_ok=False)
    ck.record(out/"setup.json",dict(seed=seed,sources=ck.source(),
              checkpoint=ck.reference(ck.locate(args.checkpoint)) if d else None))
    if args.action=="ghost":
        # Virtual scenes only. There is no code path to an OS device.
        s=world.make(721703,[0,1,2,3,4,5,6],args.device,"dev")
        tr=run_policy(net,s,"learned",steps=args.ticks)
        ck.record(out/"ghost.json",dict(source="synthetic",os_input=False,
                  start=s.start.tolist(),frames={n:v.tolist() for n,v in zip(tr._fields,tr)}))
        print(args.name,"ghost",args.ticks,"ticks/screen, OS input disabled")
    else:
        panel_test(net,seed,out/"panel.json",args.device,args.stress,args.fresh)
        from checks import retention
        ck.record(out/"legacy.json",retention(net.cpu(),seed))
