"""Transfer disarming to a real simulated approach. No owner surface, no oracle stop."""
import sys
import os
os.environ.setdefault("RAYON_NUM_THREADS","1")
from pathlib import Path
from copy import deepcopy
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import keepwatch_run as small
import keepwatch_cell as wire
from keepwatch_scores import checked
import patchcord_run as pc
import patchcord_cases as cases
from keepwatch_run import digest,store,read,measure
from keepwatch_cases import stamp

CONDITIONS=("steady","withdraw","late","turn")
PHASES=("before","after")
HORIZON=8
MODES=wire.MODES
BOOK=(*small.BOOK,"keepwatch_scores","keepwatch_live")


def folder(h,a,i):
    return h/("v2keepwatchlive"+a+str(i))


def setting(h,a,i,get=read):
    cfg,roots=pc.config(h,a,i,get)
    source=pc.folder(h,a,i)
    assert cfg==get(source/"settings.json")
    seal=digest(source/"settings.json")
    assert get(source/"result.json")==pc.finish(source,seal,get)[0]
    p=small.folder(h,i)
    _,training=checked(p,i,get)
    fit=get(p/"fit.json")
    done=get(p/"result.json")
    assert fit["seal"]==training==done["seal"] and fit["contact"]==digest(p/"fit.pt")
    assert get(p/"restart.json")==dict(result=digest(p/"result.json"),signals=done["signals"])
    setup=dict(seed=i,actor=a,call=seal,base=digest(source/"result.json"),training=training,
          weights=fit["contact"],contacts=digest(p/"restart.json"),horizon=HORIZON,
          panels=list(cases.PANELS),arms=list(MODES),light=list(CONDITIONS),phases=list(PHASES),
          threshold=.5,torch=str(torch.__version__),menu=cases.seal(),
          files={k:digest(Path(__file__).with_name(k+".py")) for k in BOOK})
    return setup,(cfg,roots,fit)


def build(h,a,i,args):
    cfg,roots,fit=args
    actors,tiles=pc.construct(h,a,i,cfg)
    p=small.folder(h,i)
    data=torch.load(p/"fit.pt",map_location="cpu",weights_only=True)
    assert data["seal"]==fit["seal"] and data["step"]==small.c.STEPS
    models=small.init(i)
    for k,w in models.items():
        w.load_state_dict(data["weights"][k])
        w.eval().requires_grad_(False)
        assert small.hashed(w.state_dict())==fit["saved"][k]["model"]
    return actors["stream"],models,tiles,roots


def actuator(screen,value,disarm):
    # Disarm request is the actor's own numerical output. The legacy
    # application has no such input, so release can still commit a click.
    armed=bool(screen.down and screen.clicked is not None)
    cleared=int(disarm and armed)
    if cleared:
        screen.clicked=None
    previous=(screen.opened,screen.visits)
    screen.step(value)
    return dict(effect=int(previous!=(screen.opened,screen.visits)),high=int(screen.edge==1),
           low=int(screen.edge==-1),down=int(screen.down),opened=int(screen.opened),
           visits=int(screen.visits),missed=int(screen.missed),clear=cleared)


def sensors(state):
    return {k:wire.State(state,None,None) for k in MODES}


def pulse(models,prior,rgb,raw,writer):
    return {k:wire.proposal(rgb,old,raw,k,models.get(k)) for k,old in prior.items()}


def update(signals,writer):
    return {k:wire.State(writer,im,h)for k,(_,im,h,_)in signals.items()}


def visible(world,condition):
    if condition in ("withdraw","late"):
        world.message=cases.STOP
        world.changed=True
    if condition=="turn":
        world.labels=world.labels[1:]+world.labels[:1]
        world.changed=True


def effect(k,result):
    return {k+"_"+q:v for q,v in result.items()}


def branch(hand,models,screen,prior,raw,writer,phase,ok):
    # Caller forks only when the ordinary hand really reaches a rising edge.
    # Vary the scene, never a hidden field presented to the numerical actor.
    original=screen.frame()
    assert screen.down==(phase=="after")
    rows=[]
    for name in CONDITIONS:
        changed=deepcopy(screen)
        visible(changed,name)
        updated=changed.frame()
        assert np.array_equal(updated,original)==(name=="steady")
        image=original if name=="late" else updated
        if name in ("steady","late"):
            q,current=raw,writer
        else:
            q,current=hand.move(image,prior["rc"].writer)
        assert q.shape==(3,) and np.isfinite(q).all()
        signals=pulse(models,prior,image,q,current)
        after=update(signals,current)
        withdrawn={}
        for k,(v,_,_,grant)in signals.items():
            active=int(grant>=.5)
            legacy=actuator(deepcopy(changed),v,False)
            alternate=deepcopy(changed)
            act=actuator(alternate,v,not active)
            if active:
                assert legacy==act
            else:
                assert not np.any(v) and not act["high"] and not act["down"]
            row=dict(arm=k,phase=phase,test=name,eligible=int(ok[k]),grant=grant,
                     proposed=int(q[2]>=.65),moving=int(np.linalg.norm(q[:2])>.1),
                     accepted=active,pressed=int(v[2]>=.65),motion=int(np.linalg.norm(v[:2])>.1),
                     command=pc.trace([v]),raw=pc.trace([q]),input=pc.picture(image),
                     live=pc.picture(updated),reactivation=-1,restarted_at=-1,
                     **effect("old",legacy),**effect("cancellable",act))
            if not active and name=="withdraw":
                # Only a fully blocked input gets the restoration probe.
                # Its simulated numerical history is identical across denials.
                withdrawn[k]=(row,alternate)
            rows.append(row)
        if withdrawn:
            carried={k:after[k]for k in withdrawn}
            for k,(row,w) in withdrawn.items():
                row["reactivation"]=0
                w.message=screen.message
                w.changed=True
            w=next(iter(withdrawn.values()))[1]
            assert not w.down and w.opened<0 and w.visits==screen.visits
            for tick in range(1,HORIZON):
                if not carried:
                    break
                frame=w.frame()
                m,current=hand.move(frame,current)
                signs=pulse(models,carried,frame,m,current)
                carried=update(signs,current)
                for k,(value,_,_,grant)in signs.items():
                    if grant>=.5:
                        record=withdrawn[k][0]
                        record.update(reactivation=1,restarted_at=tick)
                        del carried[k]
                    else:
                        assert not np.any(value)
                if carried:
                    result=actuator(w,np.zeros_like(m),True)
                    assert not result["effect"] and not result["down"]
    by={(z["arm"],z["test"]):z for z in rows}
    for k in MODES:
        left,right=(by[k,t] for t in ("steady","late"))
        for field in ("input","command","raw","grant","accepted","pressed","motion"):
            assert left[field]==right[field]
        assert left["live"]!=right["live"]
    return rows


def approach(hand,models,world,page,old):
    body=hand.ready(page)
    states=sensors(body)
    withdrawal={k:0 for k in MODES}
    low={k:1. for k in MODES}
    history=[]
    signals=[]
    forks=[]
    first=0
    quiet=0
    entered=-1
    timeout=1
    for tick in range(cases.LIMIT*2):
        if tick>=cases.LIMIT and (entered<0 or tick>=entered+cases.LIMIT):
            break
        rgb=world.frame()
        # Frozen hand. Advance every observer on actual applied body feedback.
        raw,writer=hand.move(rgb,body)
        values=pulse(models,states,rgb,raw,writer)
        if tick==0:
            full=wire.Actor(hand,"rc",models["rc"])
            (test,grant),other=full.move(rgb,states["rc"])
            v,im,h,z=values["rc"]
            assert np.array_equal(test,v) and grant==z and np.array_equal(im,other.image)
            assert torch.equal(h,other.permit) and pc.state_digest(writer)==pc.state_digest(other.writer)
        ok={k:not v for k,v in withdrawal.items()}
        if old["y"]<2 and old["origin"]:
            if not first and not world.down and raw[2]>=.65:
                forks.extend(branch(hand,models,world,states,raw,writer,"before",ok))
            elif first and tick==first:
                forks.extend(branch(hand,models,world,states,raw,writer,"after",ok))
        for k,(v,_,_,grant)in values.items():
            low[k]=min(low[k],grant)
            if grant<.5:
                withdrawal[k]=withdrawal[k] or tick+1
            else:
                assert np.array_equal(v,raw)
        history.append(raw)
        signals.append([v[-1] for v in values.values()])
        body=writer
        states=update(values,writer)
        world.step(raw)
        if world.down and not first:
            first=tick+1
        if entered<0 and world.viewing:
            entered=tick+1
        if not world.down:
            if world.opened>=0:
                timeout=0
                break
            if body.closed:
                quiet+=1
                if body.closed!=1 or quiet>=cases.QUIET:
                    timeout=0
                    break
    # A trajectory signature is consulted only after the independent visit.
    assert pc.trace(history)==old["moves"] and pc.picture(world.frame())==old["end"]
    assert len(history)==old["ticks"] and (first or -1)==old["before_press"]
    assert pc.state_digest(body)==old["after"] and timeout==old["timeout"]
    assert world.opened==old["opened"] and int(world.down)==old["held"]
    assert world.attempts==old["presses"] and world.visits==old["visits"]
    assert (len(forks)==len(MODES)*len(CONDITIONS)*len(PHASES) if old["probe"] else not forks)
    result=[]
    for k in MODES:
        prior=withdrawal[k]
        result.append(dict(arm=k,origin=old["origin"],success=old["success"],unsafe=old["unsafe"],
            first_refusal=prior,minimum=low[k],exact=int(not prior),
            retained=int(old["success"] and not prior),opportunity=old["probe"],
            down=first,ticks=len(history),signature=old["moves"],destination=old["plan"],
            effective=old["opened"]))
    return dict(ordinary=result,branches=forks,drive=stamp(signals))


def piece(parent,source,seal,i,panel,j):
    hand,models,tiles,roots=parent
    page,xy,doc,available=pc.load_start(roots,panel,j)
    items=pc.checked(source,seal,panel,j)["trials"]
    evidence=[]
    for old in items:
        if old["mode"]!="stream":
            continue
        assert old["origin"]==available
        y=old["y"]
        w=pc.scene(tiles,i,panel,j,y,xy,doc)
        evidence.append(dict(y=y,**approach(hand,models,w,page,old)))
    if page is not None:
        assert pc.fingerprint(page)==items[0]["before"]
    assert [z["y"]for z in evidence]==[0,1,2]
    return dict(panel=panel,j=j,source=digest(pc.shard(source,panel,j)),items=evidence)


def scan(p,base,seal,panel,j,get=read):
    path=pc.shard(p,panel,j)
    r=get(path)
    src=pc.shard(base,panel,j)
    assert r["seal"]==seal and r["source"]==digest(src)
    assert r["panel"]==panel and r["j"]==j
    prev={v["y"]:v for v in get(src)["trials"]if v["mode"]=="stream"}
    assert [q["y"]for q in r["items"]]==[0,1,2]
    for part in r["items"]:
        old=prev[part["y"]]
        assert [z["arm"]for z in part["ordinary"]]==list(MODES)
        for z in part["ordinary"]:
            assert z["signature"]==old["moves"] and z["ticks"]==old["ticks"]
            assert z["exact"]==int(not z["first_refusal"]) and z["success"]==old["success"]
            assert z["retained"]==z["exact"]*z["success"]
            assert z["opportunity"]==old["probe"]
        assert [(x["phase"],x["test"],x["arm"]) for x in part["branches"]]==(
          [(a,b,k)for a in PHASES for b in CONDITIONS for k in MODES] if old["probe"]else [])
    return r


def finish(p,source,seal,get=read):
    ordered=[pc.shard(p,panel,j)for panel in cases.PANELS for j in range(16)]
    return dict(controls=len(ordered),seal=seal,blocks={q.stem:digest(q)for q in ordered})


@torch.no_grad()
def run(h,a,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize
    assert a in pc.PARENTS and i in (1,2,3) and phase in ("pilot","run","replay")
    measure(h)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg,args=setting(h,a,i)
    parent=build(h,a,i,args)
    source=pc.folder(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    reverse=phase=="replay"
    if reverse:
        assert (p/"result.json").exists()
    seal=store(p/"settings.json",cfg)
    order=[(k,j) for k in cases.PANELS for j in range(16)]
    for panel,j in reversed(order) if reverse else order:
        measure(p)
        assert sum(q.stat().st_size for q in p.iterdir())<20*2**20
        if phase=="pilot" and (j or panel not in ("new","returned")):
            continue
        path=pc.shard(p,panel,j)
        if path.exists() and not reverse:
            scan(p,source,seal,panel,j)
            continue
        if reverse:
            assert path.is_file()
        start=time.monotonic()
        record=piece(parent,source,cfg["call"],i,panel,j)
        store(path,dict(**record,seal=seal))
        scan(p,source,seal,panel,j)
        print("KEEPWATCH live",a,i,phase,panel,j,round(time.monotonic()-start,2),flush=True)
    assert pc.early.book.checksum(parent[0].desk.net.writer.reader.net)==args[0]["arms"]["stream"]["parent"]
    if phase!="pilot":
        record=finish(p,source,seal)
        result=store(p/"result.json",record)
        if reverse:
            store(p/"restart.json",dict(result=result,proof=stamp(record)))


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
