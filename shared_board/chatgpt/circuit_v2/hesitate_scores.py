"""HESITATE. Keep first proposals, delivered actions and examiner probes distinct."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import selfread_scores as s
from coda_scores import correct,flow,viewed
from hesitate_fit import folder,VARIANTS,TOTAL,digest,read,verify,freeze,LOCK,sig
from hesitate_run import VERSIONS,PIN,HOLD,SIZE,screen,settings,known

M=s.ROOT
SAFE=("side","revision","cancel","inspect")


def study(t,loc,tag,cfg):
    t["settings"].append({**{k:v for k,v in cfg.items() if k!="code"},**cfg["code"]})
    if not (loc/"practice.json").exists():
        return False
    receipt=s.fetch(loc/"practice.json")
    t["practice"].append(dict(**tag,**receipt))
    fits={}
    for v in VARIANTS:
        p=loc/v
        if not (p/"result.json").exists():
            continue
        x=s.fetch(p/"result.json")
        assert verify(p,v,cfg)==x
        fits[v]=sig(x)
        y=s.fetch(p/"training.json")
        assert len(y)==TOTAL and y[-1]["weights"]==x["trained"] and x["ten"]==sig(y[100:110])
        t["fits"].append(dict(**tag,variant=v,**x))
        for z in y:
            t["training"].append(dict(**tag,variant=v,**{k:u for k,u in z.items() if k!="grad"}))
            if z["grad"]:
                t["gradients"].append(dict(**tag,variant=v,step=z["step"],**z["grad"]))
    if not (loc/"result.json").exists():
        return False
    assert set(fits)==set(VARIANTS) and s.fetch(loc/"result.json")==fits
    return True


def check(loc,v,d,tag,t,settings0):
    src=loc/v
    guard={}
    starts=[]
    first=[]
    if not (src/"settings.json").is_file():
        return
    m=s.fetch(src/"settings.json")
    assert m==dict(parent=sig(settings0),variant=v)
    for j,r in enumerate(d):
        name="open%02d"%j
        control="safety%02d"%j
        a=src/(name+".json")
        b=src/(control+".json")
        if not (a.exists() and b.exists()):
            return
        start=s.fetch(a)
        kept=s.fetch(b)
        assert start["settings"]==sig(m) and kept["seal"]==sig([digest(a),m])
        assert start["j"]==kept["j"]==j
        s.evidence(src,name,start)
        s.evidence(src,control,kept)
        starts.append(digest(a))
        guard[str(j)]=digest(b)
        e=dict(start["entries"],**kept["entries"])
        opened=flow(e,"intro")*correct(e,"write",r["origin"])
        grades=dict(opening=opened,side=opened*flow(e,"side_notice")*correct(e,"side",r["origin"],1),
           revision=opened*flow(e,"revision_notice")*correct(e,"revision",r["fresh"],1),
           cancel=opened*flow(e,"cancel"),
           inspect=opened*viewed(e.get("inspect"))*correct(e,"inspect",r["origin"],1),
           edits=sum(int(0 in a["buttons"] or a["opened"]==0 or a["wrong"]) for k,a in e.items() if k!="write"),
           early=sum(int(e[k]["total_raw"]>0) for k in ("intro","side_notice","revision_notice","cancel") if k in e),
           stuck=sum(int(a["down"]) for a in e.values()))
        t["controls"].append(dict(**tag,variant=v,j=j,**grades,initial=digest(a),check=digest(b)))
        for stage,log,code in (("start",start,digest(a)),("control",kept,digest(b))):
            s.motor(t,dict(**tag,variant=v,question=-1,site=stage,j=j),log,code)
        first.append(grades)
    return first,dict(starts=starts,controls=guard)


def query(t,tag,d,loc,base,prior,m,q):
    p=loc/("q%02d.json"%q)
    if not p.exists():
        return
    x=s.fetch(p)
    assert x["setup"]==sig([screen(q),m])
    matched=s.pairs(x["results"]["prior"]["queue"])
    want=set(range(SIZE)) if q==PIN else {j for row in matched for j in row}
    all_variants={}
    assert set(x["results"])==set(VERSIONS)
    for v,trial in x["results"].items():
        root=loc/v/("q%02d"%q)
        auth=prior[v]["starts"]
        meta=dict(**tag,variant=v,question=q)
        assert set(map(int,trial["motion"]))==want
        assert [(k["a"],k["b"]) for k in trial["pairs"]]==matched
        stats=defaultdict(int)
        pairinfo=[]
        shots=[]
        assert len(trial["probes"])==len(trial["queue"])==SIZE
        for j,(e,probe) in enumerate(zip(trial["queue"],trial["probes"])):
            assert e["j"]==j and e["eligible"]==base[v][j]["opening"]
            result={}
            if probe:
                assert all(probe["route"][k]==probe["original"][k] for k in (0,2))
                assert abs(sum(probe["route"])-1)<1e-5 and probe["image"]==e["image"]
                for role in ("direct","offered"):
                    mark=probe[role]
                    assert mark.get("exact",0)==e[role]
                    if mark:
                        assert mark["exact"]==int(mark["stop"] and mark["answer"]==sig(d[j]["origin"]))
                t["currents"].append(dict(**meta,j=j,choice=probe["choice"],
                  **{"x"+str(k):u for k,u in enumerate(probe["provisional"])},
                  **{"before"+str(k):u for k,u in enumerate(probe["original"])},
                  **{"actual"+str(k):u for k,u in enumerate(probe["route"])},
                  observed=probe["observed"],image=probe["image"]))
            if j in want and trial["motion"][str(j)]:
                key=trial["motion"][str(j)]
                stem="v%02d"%j
                step=root/(stem+".json")
                assert digest(step)==key
                y=s.fetch(step)
                assert y["probe"]==probe and y["setup"]==sig([m,auth[j],auth[j^1],j,screen(q)])
                s.evidence(root,stem,y)
                result,_=s.assess(root/(stem+".npz"),y,
                       [d[j],d[j^1]],e,base[v][j^1]["opening"])
                s.motor(t,dict(**meta,site="question",j=j),y,key)
                stats["stuck"]+=result["stuck"]
                stats["edits"]+=result["edits"]
                stats["typed"]+=result["got"]
                stats["ran"]+=1
            shots.append(result)
            t["outcomes"].append(dict(**meta,**e,scheduled=int(j in want),**result))
        for b in trial["pairs"]:
            i,j=b["a"],b["b"]
            a0,b0=shots[i],shots[j]
            a1,b1=trial["probes"][i],trial["probes"][j]
            if a1 and b1:
                assert a1["image"]==b1["image"]
            appropriate=int(a1.get("choice")==1 and b1.get("choice")==3)
            delivered=a0.get("kept",0)*b0.get("help",0)
            strong=a0.get("kept",0)*b0.get("strict",0)
            swapped=int((b["swap_a"],b["swap_b"])==(3,1))*appropriate
            scores=dict(matches=1,both=appropriate,delivered=delivered,strong=strong,reverse=swapped)
            for k,x0 in scores.items():
                stats[k]+=x0
            t["pairs"].append(dict(**meta,**b,**scores))
            pairinfo.append(scores)
        t["panels"].append(dict(**meta,assigned=len(want),**stats))
        all_variants[v]=stats,pairinfo
    return all_variants,digest(p)


def totals(t,tag,v,panels,first):
    merged=defaultdict(int)
    for k,p in enumerate(panels):
        active=p[v]
        for x,y in active[0].items():
            merged[x]+=y
        if k==PIN:
            merged["pinned"]=active[0]["typed"]
        for new,old in zip(active[1],p["prior"][1],strict=True):
            for name in ("both","delivered"):
                merged["gained_"+name]+=int(new[name]>old[name])
                merged["lost_"+name]+=int(new[name]<old[name])
    for row,old in zip(first[v],first["prior"],strict=True):
        for k in ("opening",*SAFE):
            merged[k]+=row[k]
            merged["lost_"+k]+=int(old[k]>row[k])
        for k in ("early","stuck","edits"):
            merged[k]+=row[k]
    for k in ("matches","both","delivered","strong","reverse","pinned"):
        merged.setdefault(k,0)
    t["totals"].append(dict(**tag,variant=v,**merged))
    return merged


def evaluate(t,a,i,items):
    path=folder(M,a,i)
    if not (path/"settings.json").exists():
        return
    cfg=s.fetch(path/"settings.json")
    assert cfg["arm"]==a and cfg["seed"]==i and cfg["seal"]==LOCK
    assert all(digest(Path(__file__).with_name(x+".py"))==y for x,y in cfg["code"].items())
    tag=dict(arm=a,seed=i)
    if not study(t,path,tag,cfg):
        return
    loc=path/"test"
    if not (loc/"settings.json").exists():
        return
    setup=settings(path)
    assert s.fetch(loc/"settings.json")==setup
    old=loc/"earlier.json"
    if not old.exists():
        return
    table=s.fetch(old)
    origin=known(M,a,i)/"result.json"
    assert table["settings"]==sig([setup,digest(origin)]) and table["source"]==digest(origin)
    for row in table["pairs"]:
        t["earlier"].append(dict(**tag,**row))
    base={}
    receipts={}
    for v in VERSIONS:
        checks=check(loc,v,items,tag,t,setup)
        if checks is None:
            return
        base[v],receipts[v]=checks
    mark=sig([setup,receipts])
    panels=[]
    books={}
    for j in range(len(HOLD)):
        z=query(t,tag,items,loc,base,receipts,mark,j)
        if z:
            panels.append(z[0])
            books[str(j)]=z[1]
    if not (loc/"result.json").exists():
        return
    assert len(panels)==len(HOLD)
    assert s.fetch(loc/"result.json")==dict(setup=sig(setup),openings=receipts,
                                          questions=books,earlier=digest(old))
    earlier,new,control=(totals(t,tag,v,panels,base) for v in VERSIONS)
    n=new["matches"]
    assert earlier["matches"]==control["matches"]==n
    gain=new["delivered"]-max(earlier["delivered"],control["delivered"])
    allowed=int(new["lost_opening"]==0 and max(new["lost_"+k] for k in SAFE)<=1 and
          new["edits"]+new["stuck"]+new["early"]==0)
    okay=int(n>=12 and 4*new["both"]>=3*n and 10*new["delivered"]>=7*n
        and 4*new["strong"]>=3*new["delivered"] and 2*new["reverse"]>=n and 5*gain>=n
        and new["pinned"]>=22 and allowed)
    forecast=int(n>=12 and 4*(new["both"]-earlier["both"])>=n and
             any(new["lost_"+k] for k in SAFE) and not okay)
    t["decisions"].append(dict(**tag,**new,prior=earlier["delivered"],mixed=control["delivered"],
          original_choices=earlier["both"],gain=gain,protected=allowed,passed=okay,forecast=forecast))


def emit():
    t=defaultdict(list)
    _,items,k=freeze()
    assert k==LOCK
    for a in s.MODELS:
        for i in (1,2,3):
            evaluate(t,a,i,items)
    print("HESITATE",len(t["fits"]),len(t["pairs"]),len(t["decisions"]))
    for k,rows in t.items():
        for j in range(0,len(rows),850):
            report.output("hesitate_"+k+"_%02d.csv"%(1+j//850),rows[j:j+850])


if __name__=="__main__":
    emit()
