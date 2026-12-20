"""Replay initial and return contacts and hold the final writing device to the same standard."""
from collections import defaultdict,Counter
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from doorway_scores import array
from stationery_scores import (report,earlier,physical,diagnostic,decide as gate,evidence,
             triggers,choice,exists,BANK,training,first_audit,held,probes)
from awning_run import (lock,LOCK,room,cases,settings,prior,signature,digest,CONDITIONS,
                        METHODS,FAMILIES,label,FORK)


def inspect(data,actions,layout,d):
    s=data["way"]
    assert data["index"]==d["index"] and s["hidden"]==1
    assert len(data["light"])==len(actions)==s["move"]
    assert s["restored"]==min(10,max(0,len(actions)-4))
    assert s["first"]==choice(s["initial"]) and s["second"]==choice(s["levels"])
    assert triggers(actions)==(s["contact"],s["held"])
    world=room(BANK,d,layout)
    stat=Counter()
    raw=actions.copy()
    for j,((reason,cover,returned,proposed),a) in enumerate(zip(data["light"],actions,strict=True)):
        assert np.isfinite(proposed) and 0<=cover<=459
        raw[j,2]=proposed
        if cover:
            stat["held_light"]+=1
            stat["pixels"]+=cover
            stat["in_file"]+=returned
            stat["veto"]+=int(proposed>=.65)
            stat["passed_through"]+=int(a[2]!=0.)
        else:
            assert proposed==float(a[2])
        world.step(a)
    assert not stat["passed_through"]
    assert (s["missed"],s["presses"],s["held"])==(world.missed,world.attempts,int(world.down))
    assert (s["choices"],s["accesses"],s["opened"])==(world.choices,world.visits,world.opened)
    assert data["xy"]==[world.x,world.y]
    ok,bad,why=earlier(s)
    # At a failure before the file becomes readable we can assess only the
    # outward decision. Keep it in the denominator if the Files choice was right.
    eligible=int(not ok and s["first"]==3 and (not s["read"] or s["second"]==1))
    return dict(start=s["first"],seen=s["seen"],viewed=s["read"],title=s["doc"],returning=s["second"],
        opened=s["opened"],entries=s["entered"],ready=ok,wrong=bad,stuck=s["held"],attempts=s["presses"],
        raw=len(triggers(raw)[0]),ticks=len(actions),replay=s["restored"],eligible=eligible,
        issue=why,stop=data["light"][-1][0],**{k:stat[k] for k in
            ("held_light","pixels","in_file","veto","passed_through")})


def devices(path):
    held=False
    bits=[]
    for v in path[:,2]:
        held=True if v>=.65 else False if v<=.35 else held
        bits.append(held)
    return bits


def identical(a,b,old,new,tag):
    # For the very same start, require equality through the final answer.
    if not a["entry"]:
        return 0,0,0.
    p,q=[array(k/(tag+".npy")) for k in (old,new)]
    same=int(a["trace"]==b["trace"])
    motions=int(np.array_equal(p[:,:2],q[:,:2]) and devices(p)==devices(q))
    maximum=float(np.abs(p[:,2]-q[:,2]).max()) if motions else -1.
    assert not same or motions
    if not motions:
        return same,0,maximum
    assert a["entry"]==b["entry"] and a["preserved"]==b["preserved"] and a["xy"]==b["xy"]
    for k in FORK:
        name=tag+"_"+k+".json"
        left=report.read(old/name)
        right=report.read(new/name)
        assert left["trace"]==right["trace"] and left["text"]==right["text"]
        assert left["stuck"]==right["stuck"] and left["clean"]==right["clean"]
    return same,motions,maximum


def overview(base,flat,trace):
    rows=[(a,b,c) for a,b,c in zip(base,flat,trace,strict=True)]
    possible=sum(a["eligible"] for a,b,c in rows)
    named=sum(c["ready"] for a,b,c in rows)
    better=sum(c["ready"]-b["ready"] for a,b,c in rows)
    recovered=sum(a["eligible"]*c["ready"] for a,b,c in rows)
    regression=sum(a["ready"] and not c["ready"] for a,b,c in rows)
    harmful=sum((c["wrong"]>a["wrong"] or c["stuck"]>a["stuck"] or c["passed_through"]>0) for a,b,c in rows)
    passline=(len(rows)==48 and named>=44 and 2*recovered>=possible and
              (possible<6 or better>=3) and not regression and not harmful)
    return dict(n=len(rows),prior=sum(a["ready"] for a,b,c in rows),possible=possible,
        flat=named-better,trace=named,improved=recovered,delta=better,lost=regression,
        unsafe=harmful,unchanged=sum(c["unchanged"] for a,b,c in rows),passed=int(passline))


def access(t,folder,old,h,caseid,previous,done):
    result={}
    for layout in CONDITIONS:
        rows={m:[] for m in METHODS}
        for d in cases():
            j=d["index"]
            r="r"+str(j)
            ref=report.read(old/(r+".json"))
            if not all(exists(folder/(label(j,layout,k)+".json")) for k in METHODS):
                continue
            starts=set()
            for k in METHODS:
                tag=label(j,layout,k)
                if done:
                    assert done["parts"][tag]==digest(report.DATA/folder/(tag+".json"))
                p,a,word=evidence(folder,tag,caseid)
                assert not word and p["layout"]==layout and p["mode"]==k
                starts.add((p["way"]["start"],p["way"]["history"]))
                if layout=="same" and k=="now":
                    assert p["way"]==ref["way"] and p["entry"]==ref["entry"] and p["trace"]==ref["trace"]
                    assert ref["head"]==previous
                alike,moves,peak=identical(ref,p,old,folder,r) if (layout,k)==("same","last") else (0,0,0.)
                x=dict(**h,layout=layout,arm=k,case=j,unchanged=alike,device=moves,pressure_gap=peak,**inspect(p,a,layout,d))
                rows[k].append(x)
                t["roundtrips"].append(x)
            assert len(starts)==1
        for k,v in rows.items():
            if v:
                t["surfaces"].append(dict(**h,layout=layout,arm=k,n=len(v),
                    **{key:sum(x[key] for x in v) for key in
                    "viewed title entries ready wrong stuck attempts raw ticks device held_light pixels in_file veto passed_through".split()}))
        if rows["now"]:
            result[layout]=overview(*(rows[k] for k in METHODS))
            t["access"].append(dict(**h,layout=layout,**result[layout]))
    return result

def both(t,fields,old,folder,base,cfg,results):
    panels=[]
    head=dict(**fields,phase="now")
    cold=diagnostic(t,old,base,head,"initial",probes(),3)
    prior_menu=diagnostic(t,old,base,head,"held",held()["held"],4)
    groups=[]
    for k,path,setup in (("now",old,base),("last",folder,cfg)):
        n=len(t["groups"])
        others=None
        if k=="last":
            parts=report.read(path/"complete.json")["parts"]
            others={name:parts[name] for j in range(48) for c in CONDITIONS for m in METHODS
                    for name in (label(j,c,m),) if (c,m)!=("same","last")}
            assert len(others)==240
        value=physical(t,path,setup,dict(**fields,phase=k),others)
        assert value and value["ready"]==results["same"]["prior" if k=="now" else "trace"]
        panels.append(value)
        groups.append(t["groups"][n:])
    a,b=panels
    added=lost=novel=0
    for x,y in zip(*groups,strict=True):
        assert x["index"]==y["index"]
        for key in ("pen","keys"):
            gained=int(y[key] and not x[key])
            novel+=gained
            added+=gained*int(not x["ready"] and y["ready"])
            lost+=int(x[key] and not y[key])
    old_gate=gate((cold,prior_menu,b),(cold,prior_menu,a))
    clean=int(all(results[k]["passed"] for k in CONDITIONS))
    benefit=int(added>=2 and b["unsafe"]<=a["unsafe"] and b["prior_wrong"]<=a["prior_wrong"])
    return dict(access=clean,extra=novel,newly_reached=added,lost=lost,
        trios=b["complete"]-a["complete"],risk=b["unsafe"]-a["unsafe"],held=b["stuck"]-a["stuck"],
        useful=benefit,writing=old_gate["passed"],passed=int(clean and benefit and old_gate["passed"]))


def emit():
    assert lock()==LOCK
    info=first_audit()
    t=defaultdict(list)
    for family in FAMILIES:
        for i in (1,2,3):
            f=dict(family=family,seed=i)
            suffix=family+str(i)
            path=Path("v2awning"+suffix)
            if not exists(path/"settings.json"):
                continue
            old=Path("v2stationeryafter"+suffix)
            proof=training(defaultdict(list),info,f)["after"]
            hand=report.read(Path("v2pennamefit"+str(i))/"fit.json")
            base=report.read(old/"settings.json")
            assert base==prior(family,i,proof,hand)
            cfg=report.read(path/"settings.json")
            assert cfg==settings(family,i,base)
            done=report.read(path/"complete.json") if exists(path/"complete.json") else None
            t["settings"].append(dict(**f,control=signature(base),sha=proof["weights"],nib=hand["sha"],
                    case_hash=LOCK,config=signature(cfg),**cfg["code"]))
            if done:
                assert done["head"]==signature(cfg) and len(done["parts"])==288
            scores=access(t,path,old,f,signature(cfg),signature(base),done)
            if done:
                assert all(scores[k]["n"]==48 for k in CONDITIONS)
                t["decisions"].append(dict(**f,**both(t,f,old,path,base,cfg,scores)))
    for k,rows in t.items():
        if rows:
            report.output("awning_"+k+".csv",rows)
    print("AWNING",len(t["roundtrips"]),"returns",len(t["decisions"]),"decisions")


if __name__=="__main__":
    emit()
