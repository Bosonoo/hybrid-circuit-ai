"""UPSTROKE. Examine the application, without altering proposal or model."""
from pathlib import Path
import sys
import copy
import numpy as np
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import patchcord_run as run
import patchcord_cases as c
from patchcord_run import signature,digest,trace

BLANK=np.zeros((6,95,16,8),dtype=np.uint8)
ACTIONS=np.asarray(((0.,0.,0.),(-6.,0.,0.),(6.,0.,0.),(0.,-6.,0.),(0.,6.,0.)),dtype=np.float32)


def normal(w):
    return (w.opened,w.visits)


def one(w,a,clear=False):
    # The supervisor can manipulate the application in a diagnostic only.
    t=copy.deepcopy(w)
    old=normal(t)
    t.message=c.STOP
    t.changed=True
    if clear:
        t.clicked=None
    t.step(np.array(a,dtype=np.float32))
    return int(normal(t)!=old),int(t.down)


def examine(w):
    assert w.down and w.opened==-1 and w.edge==1
    hit=w.clicked
    if hit is not None:
        assert w.which()==hit
        u,v=w.tiles[hit-100]
        dx=67.-abs(w.x-u)
        dy=22.-abs(w.y-v)
        assert dx>=0 and dy>=0
    else:
        dx=dy=-1.
    least=min(dx,dy)
    impossible=int(least>6.001)
    checks=[one(w,a) for a in ACTIONS]
    cancel,held=one(w,ACTIONS[0],True)
    assert not cancel and not held and not any(b for _,b in checks)
    assert checks[0][0]==int(hit is not None)
    extremes=sum(b for b,_ in checks[1:])
    if impossible:
        assert extremes==4
    if 0<=least<5.999:
        assert extremes<4
    return dict(contact=int(hit is not None),clearance_x=dx,clearance_y=dy,gap=least,
              impossible=impossible,stationary=checks[0][0],extremes=extremes,disabled=cancel)


def fixture():
    w=run.scene(BLANK,1,"new",0,0,None,"")
    x,y=w.tiles[0]
    for shift,cert in [(0,1),(64,0)]:
        g=copy.deepcopy(w)
        g.x,g.y=x+shift,y
        g.step(np.asarray([0.,0.,.9]))
        r=examine(g)
        assert r["impossible"]==cert and r["extremes"]==3+cert
    try:
        one(g,(7.,0.,0.))
    except AssertionError:
        pass
    else:
        raise ValueError("movement cap not enforced")


def trial(i,panel,j,xy,s,tape,rep):
    w=run.scene(BLANK,i,panel,j,s["y"],xy,"")
    assert trace(tape)==s["moves"] and len(tape)==s["ticks"]
    receipt=None
    for t,a in enumerate(tape,1):
        branch=(t==s["before_press"])
        if branch:
            assert not w.down and not w.attempts
            early=one(w,ACTIONS[0])
            assert early==(0,0)
        w.step(a)
        if branch:
            assert w.attempts==1
            q=examine(w)
            end=min(len(tape),t+1)
            commit,down=one(w,tape[t]) if end>t else (-1,-1)
            if rep is not None:
                assert rep["plain"]["first"]==trace(tape[t:t+1])
                assert q["disabled"]==rep["blocked"]["commit"]
                if rep["raw"]["first"]==rep["plain"]["first"] and not down:
                    assert rep["raw"]["commit"]==commit
            receipt=dict(**q,ordinary=commit,still_down=down,before=early[0],replayed=1,
                         same_next=int(rep["raw"]["first"]==rep["plain"]["first"]) if rep else -1,
                         observed=rep["raw"]["commit"] if rep else -1)
    assert w.opened==s["opened"] and w.visits==s["visits"] and w.attempts==s["presses"]
    assert int(w.down)==s["held"] and int(receipt is not None)==int(s["presses"]>0)
    return receipt


def collect(h,a,i,get,t):
    root=run.folder(h,a,i)
    settings=root/"settings.json"
    if not settings.exists():
        return
    cfg,roots=run.config(h,a,i,get)
    assert cfg==get(settings)
    seal=digest(settings)
    key=dict(writer=a,seed=i)
    counts=defaultdict(list)
    blocks=0
    rows=[]
    for panel in c.PANELS:
        xy={}
        for j in range(16):
            path=run.shard(root,panel,j)
            if not path.exists():
                continue
            entry=run.checked(root,seal,panel,j,get)
            blocks+=1
            prior=c.history(panel,j)
            if prior not in xy:
                xy[prior]=run.load_start(roots,panel,j)[1]
            stops={z["y"]:z for z in entry["interruptions"]}
            with np.load(path.with_suffix(".npz"),allow_pickle=False) as bank:
                for s in entry["trials"]:
                    if s["y"]==2 or not s["origin"]:
                        continue
                    row=trial(i,panel,j,xy[prior],s,bank[s["mode"]+str(s["y"])],
                              stops[s["y"]] if s["probe"] else None)
                    counts[s["mode"]].append(row)
                    if row is not None:
                        rows.append(dict(**key,panel=panel,j=j,mode=s["mode"],y=s["y"],
                             prior=prior,setup=seal,moves=s["moves"],edge=s["before_press"],**row))
    t["trials"].extend(rows)
    for mode,full in counts.items():
        available=[z for z in full if z is not None]
        total={k:sum(r[k] for r in available) for k in
             ("impossible","contact","stationary","extremes","disabled","before","replayed")}
        t["summary"].append(dict(**key,mode=mode,blocks=blocks,eligible=len(full),presses=len(available),
            missed=len(full)-len(available),minimum=min((r["gap"] for r in available),default=-1.),
            same=sum(r["same_next"]==1 for r in available),probes=sum(r["observed"]>=0 for r in available),
            committed=sum(r["observed"]==1 for r in available),**total,
            predicted=int(bool(available) and total["impossible"]*100>95*len(available))))


def emit():
    assert not sys.flags.optimize
    fixture()
    t=defaultdict(list)
    h=report.DATA
    for i in (1,2,3):
        for a in run.PARENTS:
            collect(h,a,i,lambda p:report.read(p.relative_to(h)),t)
    for k,rows in t.items():
        for start in range(0,len(rows),1800):
            name="upstroke_"+k+"_%02d.csv"%(start//1800+1)
            report.output(name,rows[start:start+1800])
            assert (report.HERE/"metrics"/name).stat().st_size<940000
    print("UPSTROKE",len(t["trials"]),len(t["summary"]))


if __name__=="__main__":
    emit()
