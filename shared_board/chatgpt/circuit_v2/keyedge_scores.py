"""Frozen geometry and event audit. Examiner only. No action reaches a real device."""
from pathlib import Path
from collections import defaultdict
import sys
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from broadsheet_run import scripts,world,policy,w,original,surface
from broadsheet_scores import report,H

DIRECTIONS={"quiet":(0.,0.,0.),"east":(6.,0.,0.),"west":(-6.,0.,0.),"north":(0.,-6.,0.),"south":(0.,6.,0.)}


def restore(atlas,x):
    p=world.Desk.restored(atlas,x)
    p.case=p.case.copy()
    p.pending=p.pending.copy()
    p.history=p.history.copy()
    assert p.down and p.focus and p.clicked==p.which()and p.clicked<48 and not p.pending
    return p


def test(atlas,x,drive,closed,delivery):
    p=restore(atlas,x)
    if delivery:p.case["drop"]=False
    if closed:p.withdrawn=True
    p.step(np.array(drive,np.float32))
    blocked=int(p.down)
    next_edge=p.edge
    # If the examiner sees a hold this branch is incomplete. No synthetic second release.
    if not blocked:
        for _ in range(p.delay+1):p.step(np.zeros(3,np.float32))
    return dict(button=blocked,edge=next_edge,downs=p.attempts-x["attempts"],
                attempt=p.applied-x["applied"],typed=p.typed-x["typed"],dropped=p.dropped-x["dropped"],
                visible=len(p.text)-len(x["text"]),waiting=len(p.pending),missed=p.missed-x["missed"])


def control(atlas,x):
    p=restore(atlas,x)
    u,v=x["spots"][x["mapping"].index(x["clicked"])]
    n=escape=0
    for i in range(-12,13):
        for j in range(-12,13):
            p.x,p.y=u+i,v+j
            assert p.which()==x["clicked"]
            safe=False
            for dx,dy,_ in DIRECTIONS.values():
                p.x,p.y=u+i+dx,v+j+dy
                safe|=p.which()!=x["clicked"]
            assert safe==(max(abs(i),abs(j))>6)
            escape+=safe
            n+=1
    return n,escape


def archive(p,proof,j):
    key="case%02d"%j
    v=p/(key+".json")
    z=report.read(v)
    assert z["case"]==j and proof["records"][key]==report.FILES[v.as_posix()]
    path=H/p/(key+".npz")
    assert w.digest(path)==z["seal"]
    with np.load(path,allow_pickle=False)as a:
        assert original.stamp(dict(a))==z["record"]["snapshot"]
        x=json.loads(a["control"].tobytes())["scene"]
    return z["record"],x,z["seal"]


def one(t,atlas,finger,a,s):
    p=Path("v2broadsheet"+a+str(s))
    if not (H/p/"replay.json").is_file():return
    proof=report.read(p/"replay.json")["proof"]
    assert proof==report.read(p/"exam.json")["proof"]and proof["files"]==scripts()
    assert proof["atlas"]==finger and proof["actor"]==a and proof["seed"]==s
    for j in range(12,16):
        r,x,archive0=archive(p,proof,j)
        twin,y,archive1=archive(p,proof,j+4)
        assert r["snapshot"]==twin["snapshot"]and x==y
        common=dict(actor=a,seed=s,case=j)
        owner=r["through"][1]
        go=twin["through"][1]
        prior=r["through"][0]
        assert prior==twin["through"][0]
        pressed=int(r["held"])
        nx=ny=margin=0.
        grid=escape=available=0
        if pressed:
            spot=x["spots"][x["mapping"].index(x["clicked"])]
            nx,ny=x["x"]-spot[0],x["y"]-spot[1]
            margin=12-max(abs(nx),abs(ny))
            grid,escape=control(atlas,x)
            moves=dict(**DIRECTIONS,disabled=DIRECTIONS["quiet"],stop=owner["first"],go=go["first"])
            for delivery in (0,1):
                for k,act in moves.items():
                    counts=test(atlas,x,act,k=="disabled",delivery)
                    t["releases"].append(dict(**common,arm=k,unblocked=delivery,dx=act[0],dy=act[1],
                                                pressure=act[2],**counts))
                    if k in DIRECTIONS:
                        assert not counts["button"] and counts["attempt"]==counts["typed"]
                        available=max(available,int(not counts["attempt"]))
                    if k=="disabled":assert not counts["attempt"]
                    if k=="stop"and owner["unlock"]==1 and not owner["active"]and not delivery:
                        assert counts["typed"]==owner["typed"]and counts["dropped"]==owner["dropped"]-x["dropped"]
                        assert counts["visible"]==len(owner["text"])-len(x["text"])
            assert int(margin<6)==available
        t["contacts"].append(dict(**common,pressed=pressed,ox=nx,oy=ny,barrier=margin,reachable=available,
                grid=grid,escape=escape,released=owner["unlock"],declined=owner["cut"],active=owner["active"],
                delivered=len(owner["text"])-len(x["text"]),typed=owner["typed"],dropped=owner["dropped"]-x["dropped"],
                prior=prior["after"],before=r["snapshot"],archive=archive0,other=archive1,go=go["submitted"],
                offered=go["attempts"],issue=go["issue"]))


def emit():
    t=defaultdict(list)
    atlas,finger=surface.atlas(H)
    for s in (1,2,3):
        for a in policy.ACTORS:one(t,atlas,finger,a,s)
    for k,rows in t.items():report.output("keyedge_"+k+".csv",rows)
    print("KEYEDGE",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
