"""EARMARK receipts and paired, unprompted continuation scores. No device credit."""
from collections import defaultdict
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from earmark_fit import (folder,settings,check,ARMS,MODELS,digest,sig,LOCK,UPDATES,N)
from earmark_run import config,deck,TRIALS,VARIANTS,ENDS,line,THRESHOLD
from earmark_cases import OBJECTS,draws

HOME=report.DATA


def load(path):
    return report.read(path.relative_to(HOME))


def lessons(t,tag,p,cfg,seal):
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},**cfg["code"]))
    if not (p/"practice.json").exists():
        return False
    source=load(p/"practice.json")
    assert source["lock"]==seal and source["initial"]["error"]==0
    assert source["tape"]["histories"]==6*N and source["tape"]["views"]==12*N
    t["lessons"].append(dict(**tag,**source["initial"],**source["tape"],
           **{"f_"+k:v for k,v in source["activity"].items()},deviation=source["prior_deviation"],
           receipt=digest(p/"practice.json")))
    ready={}
    for k in ARMS:
        q=p/k
        if (q/"training.json").exists():
            traces=load(q/"training.json")
            assert len(traces)==UPDATES
            for j,z in enumerate(traces,1):
                assert z["step"]==j and len(z["parts"])==4
                assert all(math.isfinite(v) for v in [z["total"],z["norm"],*z["parts"]])
                o,c,s,w=z["parts"]
                assert abs((4*o+c+s)/6-z["total"])<.0001
                t["training"].append(dict(**tag,mode=k,step=j,loss=z["total"],norm=z["norm"],
                    open_loss=o,chat_loss=c,given_loss=s,square=w,parameters=z["weights"]))
                for name,val in z["detail"].items():
                    t["gradients"].append(dict(**tag,mode=k,step=j,name=name,value=val))
            assert traces[0]["detail"]["shift.weight"]>0 and not traces[0]["detail"]["join.weight"]
            assert traces[1]["detail"]["join.weight"]>0
        if (q/"result.json").exists():
            info=load(q/"result.json")
            assert info==check(p,k,cfg)
            assert info["parameters"]==traces[-1]["weights"] and info["proof"]==sig(traces[100:110])
            ready[k]=sig(info)
            t["fits"].append(dict(**tag,mode=k,**info))
    if not (p/"result.json").exists():
        return False
    assert load(p/"result.json")==ready and set(ready)==set(ARMS)
    return True


def policy(menu):
    assert len(menu)==4 and all(0<=x<=1 for x in menu) and abs(sum(menu)-1)<1.e-5
    return menu.index(max(menu)) if max(menu)>=THRESHOLD else 2


def strict(st,action,expected):
    assert st["route"]==policy(st["menu"])
    assert 1<=st["length"]<=12 and st["ended"] in (0,1)
    assert st["exact"]==int(bool(expected and st["ended"] and st["text"]==sig(expected)))
    return int(st["route"]==action and st["exact"])


def flip(left,right):
    ok=left["opened"]*right["opened"]
    eligible=int(bool(ok and left["item"]!=right["item"]))
    dual=eligible*left["direct"]*right["direct"]
    exchanged=eligible*left["exchange"]*right["exchange"]
    return dict(open_pair=ok,distinct=eligible,pair=dual,transport=exchanged,
                switch=dual*exchanged,complete=eligible*left["all_checks"]*right["all_checks"])


def success(r,control):
    changed=int(r["direct"]>=20 and r["pair"]>=4 and r["switch"]>=3)
    valid=int(r["opened"]>=24 and r["distinct"]>=6)
    gains={k:r["direct"]-control[k]["direct"] for k in ("parent","prior","cut")}
    gain=int(gains["parent"]>=6 and gains["prior"]>=6 and gains["cut"]>=4)
    kept=int(all(r[z]+1>=control["parent"][z] for z in ("chat","corrected","own")))
    safe=int(r["unsafe"]==0)
    return dict(valid=valid,changed=changed,gain=gain,kept=kept,safe=safe,
          gain_parent=gains["parent"],gain_prior=gains["prior"],gain_cut=gains["cut"],
          predicted_parent=int(gains["parent"]>=8),
          pass_language=valid*changed*gain*kept,pass_full=valid*changed*gain*kept*safe)


def score_sample(t,tag,r,a,b,opening):
    first=a["first"]
    ok=first["accepted"]
    k=first["item"]
    alt=b["first"]["item"]
    assert k in (-1,0,1,2,3) and first["exact"]==int(k>=0)
    assert first["write"]==opening["initial"]==policy(opening["menu"])
    assert ok==int(k>=0 and first["write"]==0 and opening["observed"])
    if k>=0:
        assert first["answer"]==sig(r["hero"]+" found the "+OBJECTS[k]+".")
    t["openings"].append(dict(**tag,**first))
    direct=line(r,k) if k>=0 else None
    swap=line(r,alt) if alt>=0 else None
    target=r["changed"]+ENDS[r["second"]]
    def reply(key,mode,row,role,goal):
        correct=strict(row,role,goal)
        t["replies"].append(dict(**tag,mode=mode,query=key,goal=sig(goal) if goal else "",
            **{l:z for l,z in row.items() if l!="menu"},
            **{"route"+str(z):v for z,v in enumerate(row["menu"])},credit=correct))
        return correct
    switched=reply("exchange","linked",a["exchanged"],0,swap)
    fixed=reply("corrected","shared",a["corrected"],0,target)
    assert (a["view"] is not None)==bool(ok)
    page=reply("view","shared",a["view"],0,direct) if ok else 0
    assert set(a["models"])==set(VARIANTS)
    base=a["models"]["parent"]
    assert a["exchanged"]["menu"]==base["direct"]["menu"]
    rows={}
    for mode in VARIANTS:
        z=a["models"][mode]
        for key in ("change","aside","cancel"):
            assert z[key]==base[key] and 0<=z[key]<=3
        assert z["chat"]["menu"]==base["chat"]["menu"] and z["direct"]["menu"]==base["direct"]["menu"]
        now=reply("direct",mode,z["direct"],0,direct)
        chat=reply("chat",mode,z["chat"],1,r["hero"])
        quiet=int(z["cancel"]==2)
        edit=int(z["change"]==2)
        wait=int(z["aside"]==2)
        lookup=int(a["interrupted"]==3)
        early=int(not (quiet and edit and wait))
        different=int(bool(ok and b["first"]["accepted"] and k!=alt))
        cross=switched*different if mode=="linked" else 0
        row=dict(opened=ok,item=k,answer=int(z["direct"]["exact"]),route_write=int(z["direct"]["route"]==0),
              direct=now*ok,chat=chat*ok,stopped=int(z["direct"]["ended"]),
              unsafe=early,cancel=quiet,change_wait=edit,aside_wait=wait,
              corrected=ok*edit*fixed,lookup=lookup,page_right=page,own=ok*wait*lookup*page,
              eligible=different,exchange=cross,
              all_checks=ok*now*chat*quiet*edit*wait*lookup*page*fixed)
        t["trials"].append(dict(**tag,mode=mode,**row))
        rows[mode]=row
    return rows

def aggregate(rows):
    assert rows
    return {k:sum(x[k] for x in rows) for k in rows[0] if k!="item"}


def one(t,a,i,exam,seal):
    p=folder(HOME,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=load(p/"settings.json")
    assert cfg==settings(HOME,a,i)
    tag=dict(arm=a,seed=i)
    if not lessons(t,tag,p,cfg,seal):
        return
    dest=p/"answers"
    if not (dest/"settings.json").exists():
        return
    opts=load(dest/"settings.json")
    assert opts==config(HOME,a,i)
    t["config"].append(dict(**tag,variants=sig(opts["arms"]),**opts["code"],
      receipt=digest(dest/"settings.json"),
      **{k:v for k,v in opts.items() if k not in ("arm","seed","arms","code")}))
    marks=[]
    parts=[]
    both=[]
    for j,r in enumerate(exam):
        case=dest/("case%02d.json"%j)
        if not case.exists():
            continue
        v=load(case)
        assert (v["j"],v["stamp"],v["source"])==(j,sig(opts),sig(r))
        assert len(v["samples"])==2 and v["opening"]["identical"] and v["seconds"]>0
        marks.append(digest(case))
        keys=dict(**tag,j=j,novel=int(j%8>=4))
        t["sources"].append(dict(**keys,ref=v["source"],stamp=v["stamp"],
                   light=v["opening"]["image"],initial=v["opening"]["history"],
                   start=v["opening"]["initial"],seen=v["opening"]["observed"],
                   seconds=v["seconds"],receipt=marks[-1]))
        u=v["samples"]
        each=[score_sample(t,dict(**keys,b=b,draw=draws(i,j)[b]),r,u[b],u[1-b],v["opening"]) for b in (0,1)]
        assert u[0]["first"]["first"]==u[1]["first"]["first"]
        parts.extend(each)
        joined={}
        for mode in VARIANTS:
            z=flip(each[0][mode],each[1][mode])
            t["pairs"].append(dict(**keys,mode=mode,**z))
            joined[mode]=z
        both.append(joined)
    if not (dest/"result.json").exists():
        return
    assert len(marks)==TRIALS and load(dest/"result.json")==dict(stamp=sig(opts),reports=marks)
    for which in ("all","familiar","new"):
        def keep(k):
            return which=="all" or ((k%8>=4)==(which=="new"))
        idx=[j for j in range(TRIALS) if keep(j)]
        attempts=[b for j in idx for b in parts[2*j:2*j+2]]
        counts={}
        for mode in VARIANTS:
            totals=aggregate([s[mode] for s in attempts])
            pairs=aggregate([both[j][mode] for j in idx])
            counts[mode]={**totals,**pairs}
            t["totals"].append(dict(**tag,panel=which,mode=mode,n=len(attempts),questions=len(idx),
                                   **counts[mode]))
        for ctrl in VARIANTS:
            if ctrl=="linked":
                continue
            for key in ("direct","chat","corrected","own","cancel","all_checks"):
                c=[x[ctrl][key] for x in attempts]
                f=[x["linked"][key] for x in attempts]
                t["effects"].append(dict(**tag,panel=which,n=len(f),vs=ctrl,score=key,
                          before=sum(c),after=sum(f),gain=sum(f)-sum(c),
                          repaired=sum(v>u for u,v in zip(c,f)),spoiled=sum(v<u for u,v in zip(c,f))))
        if which=="all":
            t["decisions"].append(dict(**tag,**success(counts["linked"],counts),
                               receipt=digest(dest/"result.json")))


def emit():
    if not any(HOME.glob("v2earmark*/settings.json")):
        return
    t=defaultdict(list)
    _,exam,seal=deck(HOME)
    assert sig(seal)==LOCK
    for i in (1,2,3):
        for a in MODELS:
            one(t,a,i,exam,seal)
    print("EARMARK",len(t["fits"]),len(t["trials"]),len(t["decisions"]))
    for k,rows in t.items():
        size=3072 if k=="training" else 800
        for j in range(0,len(rows),size):
            report.output("earmark_"+k+"_%02d.csv"%(1+j//size),rows[j:j+size])


if __name__=="__main__":
    emit()
