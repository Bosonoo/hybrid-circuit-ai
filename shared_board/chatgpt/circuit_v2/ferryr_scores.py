"""FERRYR. Check complete replay, causal prefix and outcome changes."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ferryr_run import place,previous,new,SCENES,BODIES,HOLD,DURATION,signature,digest
from ferry_replay import validate
from ferry_scores import summary,grade
from keyway_world import atlas

ROOT=report.DATA
TAGS=("proposal","choice","reached","task","view","panel","topic","j","read","spelled","intended")
STABLE=("levels","letters","proposal","decision","first_image","read")


def records(place,k):
    with np.load(place/(k+".npz"),allow_pickle=False) as s:
        return np.split(s["actions"],s["end"][:-1])


def crossing(a,b):
    """First differing tick. Old controller must be unable to keep moving."""
    assert a.ndim==b.ndim==2 and a.shape[1]==b.shape[1]==7
    assert a[:,6].max()<=HOLD and b[:,6].max()<=DURATION
    l=min(len(a),len(b))
    diff=np.flatnonzero(np.any(a[:l]!=b[:l],axis=1))
    if len(diff)==0:
        assert len(a)==len(b)
        return -1
    t=int(diff[0])
    assert t>HOLD and a[t-1,6]==a[t,6]==HOLD and b[t,6]==HOLD+1
    assert not np.any(a[t,:4]) and b[t,2]==0 and b[t-1,2]==0
    return t


def pair(before,after,v,w,a,b):
    for k in TAGS:
        assert before[k]==after[k]
    assert len(v["lines"])==len(w["lines"])
    for x,y in zip(v["lines"],w["lines"],strict=True):
        for k in STABLE:
            assert x[k]==y[k]
    t=crossing(a,b)
    if t<0:
        assert before==after and v==w
    else:
        assert before["code"]==8
    for z in (a,b):
        assert not z[z[:,6]>0,2].any()
    def masked(z):
        return int(bool(((z[:,6]>0)&(z[:,3]>=.65)).any()))
    hazards=tuple(int(after[k] and not before[k]) for k in ("wrong_press","raw_forbidden","down"))
    return dict(**{k:before[k] for k in TAGS},old=before["proper"],new=after["proper"],
       failed_hold=int(before["code"]==8),first_delta=t,changed=int(t>=0),
       old_age=int(a[:,6].max()),new_age=int(b[:,6].max()),proposed_old=masked(a),proposed_new=masked(b),
       old_pressed=before["pressed"],new_pressed=after["pressed"],
       raw_after=after["raw"],forbidden=after["forbidden"],old_code=before["code"],new_code=after["code"],
       goal_changes=int(np.sum((b[1:,4]!=b[:-1,4]) & (b[:-1,4]>=0))),
       gained=int(after["proper"] and not before["proper"]),lost=int(before["proper"] and not after["proper"]),
       unsafe=int(any(hazards)),new_wrong=hazards[0],new_raw=hazards[1],new_stuck=hazards[2])


def test_gate(before,after,changes):
    pre,post=map(grade,(before,after))
    assert len(before)==len(after)==len(changes)==956
    for k in ("point_eligible","type_eligible","moving_eligible"):
        assert pre[k]==post[k]
    occlusion=[r for r in changes if r["panel"]=="plain" and r["failed_hold"]]
    gain=sum(r["gained"] for r in occlusion)
    n=post["moving_eligible"]
    add=post["point_both"]-pre["point_both"]
    motor=(n>0 and 10*post["moving_done"]>=9*n and
           all(post[k+"_eligible"]>=20 and 100*post[k+"_both"]>=95*post[k+"_eligible"]
               for k in ("point","type")))
    clean=not any(r["lost"] or r["unsafe"] for r in changes)
    return dict(**post,previous=pre["point_both"],added=add,plain_8=len(occlusion),plain_return=gain,
                half=int(bool(occlusion and gain*2>=len(occlusion))),
                **{k:sum(v[k] for v in changes) for k in ("gained","lost","new_wrong","new_raw",
                     "new_stuck","changed","proposed_old","proposed_new","unsafe")},
                rates=int(motor),narrow=int(motor and clean and add>=5))


def emit():
    eye,_=atlas(ROOT)
    t=defaultdict(list)
    for i in (1,2,3):
        for f in BODIES:
            m=dict(seed=i,family=f)
            p=place(Path(),f,i)
            d=previous(Path(),f,i)
            if not (ROOT/p/"settings.json").is_file():
                continue
            origin=report.read(d/"settings.json")
            ref=report.read(d/"result.json")
            cfg=report.read(p/"settings.json")
            assert cfg==new(origin,ROOT/d)
            done=(ROOT/p/"result.json").is_file()
            if done:
                complete=report.read(p/"result.json")
                assert complete["config"]==signature(cfg) and set(complete["panels"])==set(SCENES)
            t["settings"].append(dict(**m,hold=DURATION,earlier=HOLD,file=signature(cfg),
                    control=cfg["control"],source=cfg["intervention"],done=int(done)))
            before=[]
            after=[]
            comparisons=[]
            for k in SCENES:
                file=k+".json"
                if not (ROOT/p/file).exists():
                    assert not done
                    continue
                prior=report.read(d/file)
                now=report.read(p/file)
                assert digest(ROOT/d/file)==ref["panels"][k]
                if done:
                    assert digest(ROOT/p/file)==complete["panels"][k]
                for path,v,lock in ((d,prior,origin),(p,now,cfg)):
                    assert v["config"]==signature(lock) and digest(ROOT/path/(k+".npz"))==v["actions"]
                old=validate(ROOT/d,k,prior,eye)
                current=validate(ROOT/p,k,now,eye)
                changed=[pair(*r) for r in zip(old,current,prior["rows"],now["rows"],
                       records(ROOT/d,k),records(ROOT/p,k),strict=True)]
                t["receipts"].append(dict(**m,panel=k,receipt=digest(ROOT/p/file),parent=ref["panels"][k],
                       actions=now["actions"],n=len(old),changes=sum(r["changed"] for r in changed),
                       seconds=now["seconds"]))
                t["changes"].extend(dict(**m,**v) for v in changed)
                for v in sorted({r["view"] for r in current}):
                    subset=[r for r in current if r["view"]==v]
                    t["panels"].append(dict(**m,panel=k,view=v,**summary(subset)))
                before.extend(old)
                after.extend(current)
                comparisons.extend(changed)
            if done:
                t["decisions"].append(dict(**m,**test_gate(before,after,comparisons)))
    print("FERRYR",len(t["changes"]),len(t["decisions"]))
    for k,rows in t.items():
        for j in range(0,len(rows),2000):
            suffix=("_%02d"%(1+j//2000)) if k=="changes" else ""
            assert suffix or j==0
            report.output("ferryr_"+k+suffix+".csv",rows[j:j+2000])


if __name__=="__main__":
    emit()
