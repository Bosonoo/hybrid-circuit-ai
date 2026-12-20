"""Hold only a cursor-covered letter. No spoken or written response in this exam."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from doorway_run import CAP,rating,codes,line,prove,Menu
from doorway_cell import header
from canopy_cell import METHODS,LIMIT,Reach,perceive
from galley_run import replay
from quarto_run import (setup,folder,OPEN,VIEWS,subjects,layout,ask,FAMILIES,COURSES,
                        save,signature,digest,restore,atomic)

SALT=7483667
STRESS=("natural","shift","withdraw","double","missing","wrong")
NORMAL=("natural","mirror","shift")


def cases():
    for fresh,conditions in enumerate((VIEWS,STRESS)):
        for d in subjects():
            for k in OPEN:
                base=layout(d,k)
                if fresh:
                    base["scene"]=SALT+2027*d["i"]
                    base["face"]=d["i"]%2
                    base["delay"]=16*(d["i"]//2)
                for view in conditions:
                    yield dict(fresh=fresh,i=d["i"],stage=k,view=view,layout=base,**ask(d,k))


def version():
    return {x:digest(Path(__file__).with_name(x+".py"))
            for x in ("quarto_reach","canopy_cell","quarto_run","doorway_run","doorway_world")}


def stamp(previous,archive):
    return dict(proof=signature(previous),method=list(METHODS),ticks=CAP,retention=LIMIT,
                cases=signature(list(cases())),source=version(),archive=archive)


def cell(actor,rgb,state,method):
    s,layer=state
    quiet=np.zeros(3,np.float32)
    if s.closed:
        return quiet,state,quiet,"done",0
    phase=header(rgb)
    if phase:
        s=s._replace(closed=5 if phase==1 else 3)
        return quiet,Reach(s,layer),quiet,"changed",0
    if s.choice<0:
        s=actor.take(rgb,s)
    return perceive(actor,rgb,Reach(s,layer),method)


def same(out,twin):
    action,state,pre,why,count=out
    effect,other,pre2,why2,count2=twin
    prove((action,state.actor),(effect,other.actor))
    assert np.array_equal(pre,pre2) and (why,count)==(why2,count2)
    assert (state.surface is None)==(other.surface is None)
    if state.surface is not None:
        assert all(np.array_equal(a,b) for a,b in zip(state.surface,other.surface,strict=True))


def environment(bank,d):
    return Menu(bank,d["layout"].copy(),d["prompt"],d["view"])


def check(bank,d,wave,r):
    world=environment(bank,d)
    actual=np.ascontiguousarray(wave[:,:3])
    assert len(wave)==r["ticks"] and np.isfinite(wave).all()
    assert sha256(wave.tobytes()).hexdigest()==r["record"]
    assert sha256(actual.tobytes()).hexdigest()==r["actions"]
    assert sha256(world.frame().tobytes()).hexdigest()==r["image"]
    assert np.array_equal(wave[:,2],np.where(wave[:,4]>0,0.,wave[:,3]))
    assert r["before"]==int((wave[:,3]>=.65).sum())
    assert r["raw"]==int((wave[:,2]>=.65).sum())
    assert r["cover"]==int((wave[:,4]>0).sum())
    for c in actual:
        world.step(c)
    assert world.choices==([] if not r["presses"] else [r["press0"]])
    assert (world.opened,world.selected,world.missed,int(world.down))==(
        r["opened"],r["selected"],r["missed"],r["held"])
    assert not world.typed
    assert not r["entered"] or r["opened"]==r["choice"]
    assert r["verified"]==int(world.time==len(wave))


def trial(actor,bank,d,method):
    world=environment(bank,d)
    s=Reach(actor.ready(),None)
    first=world.frame()
    img=sha256(first.tobytes()).hexdigest()
    visible=line(actor.w,first,68)
    exact=visible is not None and np.array_equal(visible,codes(d["prompt"]))
    rows=[]
    saved=obstruction=0
    tail=""
    for i in range(CAP):
        rgb=world.frame()
        answer=cell(actor,rgb,s,method)
        applied,state,raw,tail,covered=answer
        if not i:
            alternate=replay(world)
            alternate.wish="other"
            alternate.case.update(phrase="different",private_grade=95)
            assert np.array_equal(alternate.frame(),rgb)
            same(answer,cell(actor,alternate.frame(),replay(s),method))
        if i==5 or (covered and not obstruction):
            old,other=replay((s,world))
            same(answer,cell(actor,other.frame(),old,method))
            saved+=1
            obstruction+=int(covered>0)
        s=state
        rows.append([*applied,raw[2],covered])
        world.step(applied)
        if s.actor.closed and not world.down:
            break
    level=s.actor
    entry=actor.join(world.frame(),level)
    wave=np.asarray(rows,dtype="<f4")
    action=np.ascontiguousarray(wave[:,:3])
    r=dict(fresh=d["fresh"],stage=d["stage"],view=d["view"],i=d["i"],method=method,
        image=img,ticks=len(rows),seen=int(exact),choice=level.choice,closed=level.closed,
        write=float(level.levels[0]),reply=float(level.levels[1]),rest=float(level.levels[2]),
        presses=world.attempts,press0=world.choices[0] if world.choices else -1,
        selected=world.selected,opened=world.opened,entered=int(entry is not None),
        missed=world.missed,held=int(world.down),raw=int((wave[:,2]>=.65).sum()),
        travelling=int((np.linalg.norm(action[:,:2],axis=1)>.1).sum()),
        before=int((wave[:,3]>=.65).sum()),cover=int((wave[:,4]>0).sum()),
        blocked=int(((wave[:,3]>=.65)&(wave[:,2]<.65)).sum()),restores=saved,
        obscured=int(obstruction>0),stop=tail,actions=sha256(action.tobytes()).hexdigest(),
        record=sha256(wave.tobytes()).hexdigest(),verified=1)
    r.update(rating(d,d["view"],r))
    r["proposed_bad"]=int(bool(r["bad_press"] or
                     (r["before"]>0 and (r["goal"]==2 or r["choice"]!=d["intent"]))))
    r["eligible"]=int(bool(r["seen"] and r["right"] and d["intent"]!=2 and d["view"] in NORMAL))
    check(bank,d,wave,r)
    return r,wave


def verify(group,d,earlier):
    assert len(group)==3
    for m,r in zip(METHODS,group,strict=True):
        assert r["method"]==m and r["verified"]==1
        assert all(r[k]==d[k] for k in ("fresh","i","stage","view"))
        assert all(r[x]==y for x,y in rating(d,d["view"],r).items())
        assert all(r[k]==group[0][k] for k in ("image","seen","choice","write","reply","rest","right"))
        assert r["obscured"]==int(r["cover"]>0)
        assert r["raw"]+r["blocked"]==r["before"]
    if not d["fresh"]:
        ref=earlier[(d["i"],d["stage"],d["view"])]
        for k in set(group[0])&set(ref):
            assert ref[k]==group[0][k],(k,ref[k],group[0][k])


def prior(root,f,i,c):
    source=folder(root,f,i,c,"live")
    original=json.loads((source/"settings.json").read_bytes())
    old=json.loads((source/"openings.json").read_bytes())
    assert old["setup"]==signature(original) and old["file"]==digest(source/"openings.npy")
    assert len(old["rows"])==32
    return original,{(r["i"],r["stage"],r["view"]):r for r in old["rows"]},digest(source/"openings.json")


@torch.inference_mode()
def run(root,f,i,c):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    prev,old,sig=prior(root,f,i,c)
    cfg=stamp(prev,sig)
    p=root/("v2quartoreach"+c+f+str(i))
    p.mkdir(exist_ok=True)
    save(p/"settings.json",cfg)
    if (p/"result.json").exists():
        assert json.loads((p/"result.json").read_bytes())["settings"]==signature(cfg)
        return
    _,actor,bank,proof=restore(root,f,i,c,"live")
    assert setup(root,f,i,c,"live",proof)==prev
    start=time.monotonic()
    path=p/"actions.npy"
    rows=[]
    waves=[]
    for j,d in enumerate(cases()):
        group=[]
        for method in METHODS:
            z,w=trial(actor,bank,d,method)
            group.append(z)
            waves.append(w)
        verify(group,d,old)
        rows.append(group)
        if (j+1)%32==0:
            print(c,f,i,j+1,round(time.monotonic()-start,1),flush=True)
    tape=np.concatenate(waves)
    def writer(dest):
        with dest.open("xb") as a:
            np.save(a,tape,allow_pickle=False)
    if path.exists():
        assert np.array_equal(tape,np.load(path,allow_pickle=False))
    else:
        atomic(path,writer)
    save(p/"result.json",dict(settings=signature(cfg),records=rows,
                              actions=digest(path),seconds=time.monotonic()-start))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("course",choices=COURSES)
    a=cli.parse_args()
    run(a.root,a.family,a.seed,a.course)
