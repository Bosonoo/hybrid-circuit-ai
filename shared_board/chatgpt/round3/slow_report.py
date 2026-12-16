"""R3SLOW. Exact full-utterance checks from the public files alone."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from slow_visits import SALTS,stories,keep,prior,N,batch,cross
from slow_contact import TAGS,OUT,CODE,signature,verify,K,M
from topic_report import read,write,check


def scores(tag):
    root=OUT/CODE
    seed=int(tag[-1])
    verify(seed)
    calibration=read(root,tag+"_base.json")
    teacher=read(OUT/"R3Z",tag+"_fit.json")
    assert calibration["elements"]==K*M and calibration["count"]==6
    for k,a in (("selector","router"),("ear","prior"),("bridge","final")):
        assert calibration[k]==teacher[a]
    data=read(root,tag+"_test.json")
    assert tag==data["tag"]
    days=data["days"]
    assert [d["day"] for d in days]==[1,2,3]
    assert all(d["tag"]==tag and d["initial"]==days[0]["initial"] for d in days)
    for earlier,later in zip(days,days[1:]):
        assert earlier["update"]["weights"]==later["loaded"]
        assert earlier["raw_written"]==later["raw_loaded"]
    assert days[1]["exchanged"]==days[1]["loaded"]!=days[1]["donor"]
    extra={"awake":1,"full2":2,"full3":3}
    labels=[{"awake","full2","full3"},{"main","cross","blank","native","letters","raw"},{"main","blank","raw"}]
    for d,lab in zip(days,labels,strict=True):
        assert d["tests"].keys()==lab
        for k,tape in d["tests"].items():
            world=batch(extra.get(k,d["day"]))
            assert len(tape)==(8 if k in ("cross","blank","native","letters") else len(world[0]))
            for t,e in enumerate(tape):
                assert e["prompts"]==signature([p[t][0] for p in world])
                assert all(len(v)==len(world) for l,v in e.items() if l!="prompts")
    checks=days[2]["hold"]
    assert checks.keys()=={"blank","main"}
    items=[x for s in SALTS for x in keep(s)]
    retained={k:check(v,items) for k,v in checks.items()}
    summary=[]
    uncertainty=[]
    for pair,salt in enumerate(SALTS):
        people=stories(salt)
        start=pair*N*2
        vectors={}
        def mark(k,value):
            vectors[k]=np.asarray(value,dtype=float)
            assert vectors[k].shape==(N*2,)
        for d in days:
            for name,record in d["tests"].items():
                day=extra.get(name,d["day"])
                code=name+str(day) if name not in extra else name
                bundle={}
                for i,story in enumerate(people):
                    line=story[day-1]
                    who=start+i
                    joint=1
                    cap=0
                    parts={}
                    for t,e in enumerate(record):
                        _,target,kind,_=line[t]
                        reply=e["lines"][who]
                        limit=e["caps"][who]
                        right=reply==target and not limit
                        parts.setdefault(kind,[]).append(right)
                        if kind in ("recall","changed","old","added","missing"):
                            joint*=int(right)
                        if kind in ("recall","changed","old","added","missing","follow","current","edit","teach"):
                            cap=max(cap,int(limit))
                        if kind=="changed":
                            parts.setdefault("stale",[]).append(reply==prior(salt,i,line[t]) and not limit)
                        if name=="cross" and kind=="recall":
                            donor=batch(day)[cross(who)][t][1]
                            assert target!=donor
                            parts.setdefault("donor",[]).append(reply==donor and not limit)
                    if day>1:
                        parts["joint"]=[joint]
                    parts["caps"]=[cap]
                    for k,a in parts.items():
                        bundle.setdefault(k,[]).append(np.mean(a))
                for k,v in bundle.items():
                    mark(code+"_"+k,v)
        for k in ("name","cup","draw","unknown"):
            for m in retained:
                values=[]
                for i in range(start,start+2*N):
                    idx=[t for t,x in enumerate(items[i]) if t>=5 and x[2]==k]
                    assert idx
                    values.append(retained[m][i,idx].mean())
                mark("control_"+m+"_"+k,values)
            mark("keep_"+k,vectors["control_main_"+k]-vectors["control_blank_"+k])
        for arm in ("blank","letters","native","raw","cross"):
            mark(arm+"_cost",vectors["main2_recall"]-vectors[arm+"2_recall"])
        for day in (2,3):
            mark("pair"+str(day),np.tile(vectors["main"+str(day)+"_joint"].reshape(2,N).min(0),2))
        bars=dict(main2_recall=80,blank_cost=50,main3_old=70,main3_changed=80,main3_added=80,
                  main2_missing=90,main3_missing=90,main2_follow=50,main3_follow=50,
                  cross2_donor=80,cross_cost=50,main2_joint=60,main3_joint=60,
                  keep_name=-3,keep_cup=-3,keep_draw=-3)
        ceilings=dict(main3_stale=5,awake_caps=0,main2_caps=0,main3_caps=0)
        row=dict(model=tag[0],seed=seed,salt=salt)
        pct={}
        rng=np.random.default_rng(salt+17429)
        b=rng.multinomial(N,np.full(N,1./N),size=2000)
        for k,v in vectors.items():
            pct[k]=float(v.mean())*100.
            clustered=v.reshape(2,N).mean(0)
            a,z=np.percentile(100.*(b @ clustered)/N,[2.5,97.5])
            uncertainty.append(dict(**row,key=k,rate=pct[k],low=a,high=z))
        fail=[k for k,p in bars.items() if pct[k]<p]
        fail.extend(k for k,p in ceilings.items() if pct[k]>p)
        summary.append(dict(**row,**pct,passed=int(not fail),failed="|".join(fail)))
    return summary,uncertainty


def report(tags):
    result=[]
    intervals=[]
    for tag in tags:
        a,b=scores(tag)
        result.extend(a)
        intervals.extend(b)
        for r in a:
            print(tag,r["salt"],*[round(r[k],2) for k in ("main2_recall","main3_old","main3_changed",
                   "main3_added","main2_joint","main3_joint","native_cost","letters_cost")],r["failed"],flush=True)
    if tuple(tags)==tuple(TAGS):
        write(OUT/CODE/"per_panel.csv",result)
        write(OUT/CODE/"intervals.csv",intervals)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    report(cli.parse_args().jobs)
