"""HESITATER. Regrade all physical branches and verify the unchanged repeat."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from hesitate_scores import check,totals,s,M,SAFE
from hesitater_cases import prepare,VARIANTS,PANELS,HOLD,FRESH,SIZE,PIN,screen
from hesitater_run import VERSIONS,settings
from hesitater_fit import LOCK,folder,sig,digest,validate,base,TOTAL


def study(t,root,ref,tag):
    cfg=s.fetch(root/"settings.json")
    assert all(cfg[k]==x for k,x in tag.items())
    assert cfg["seal"]==LOCK and cfg["settings"]==digest(ref/"settings.json")
    assert cfg["base"]==digest(ref/"result.json") and cfg["source"]==digest(ref/"active"/"parameters.f32")
    assert all(digest(Path(__file__).with_name(name+".py"))==h for name,h in cfg["programs"].items())
    t["settings"].append({**{k:v for k,v in cfg.items() if k!="programs"},**cfg["programs"]})
    if not (root/"practice.json").exists():
        return False
    t["practice"].append(dict(**tag,**s.fetch(root/"practice.json")))
    records={}
    for v in VARIANTS:
        p=root/v
        if not (p/"result.json").exists():
            continue
        x=validate(p,cfg,v)
        assert s.fetch(p/"result.json")==x
        log=s.fetch(p/"training.json")
        assert len(log)==TOTAL and x["ten"]==sig(log[100:110])
        assert all(x["adjust"][n]==log[-1]["level"+str(n)] for n in range(4))
        t["fits"].append(dict(**tag,variant=v,**x))
        for r in log:
            t["training"].append(dict(**tag,variant=v,**r))
        records[v]=sig(x)
    if not (root/"result.json").exists():
        return False
    assert set(records)==set(VARIANTS) and s.fetch(root/"result.json")==records
    return True


def query(t,tag,d,loc,base,prior,m,q):
    p=loc/("q%02d.json"%q)
    if not p.exists():
        return
    x=s.fetch(p)
    assert x["setup"]==sig([screen(tag["panel"],q),m])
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
                assert y["probe"]==probe and y["setup"]==sig([m,auth[j],auth[j^1],j,screen(tag["panel"],q)])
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



def compare(p,q):
    # Check every menu, body measurement, stop and spelling, ignoring timing
    # of the host and identity stamps belonging to the separate experiment.
    a,b=s.fetch(p),s.fetch(q)
    for k in ("entries","answers","actions"):
        assert a[k]==b[k],k
    return len(a["entries"])


def repeat(t,tag,reference,loc):
    checked=0
    history=s.fetch(reference/"result.json")
    assert set(history["questions"])==set(map(str,range(len(HOLD))))
    for j in range(SIZE):
        for name,k in (("open","starts"),("safety","controls")):
            suffix=name+"%02d.json"%j
            proof=history["openings"]["active"][k]
            expected=proof[j] if k=="starts" else proof[str(j)]
            initial=reference/"active"/suffix
            assert digest(initial)==expected
            checked+=compare(initial,loc/"prior"/suffix)
    for k in range(len(HOLD)):
        request="q%02d"%k
        p=reference/(request+".json")
        assert digest(p)==history["questions"][str(k)]
        old=s.fetch(p)["results"]["active"]
        new=s.fetch(loc/(request+".json"))["results"]["prior"]
        assert old["probes"]==new["probes"] and old["pairs"]==new["pairs"]
        assert set(old["motion"])==set(new["motion"])
        for j,proof in old["motion"].items():
            if not proof:
                assert not new["motion"][j]
                continue
            name=request+"/v%02d.json"%int(j)
            prior=reference/"active"/name
            assert digest(prior)==proof
            checked+=compare(prior,loc/"prior"/name)
    t["repeated"].append(dict(**tag,entries=checked,original=digest(reference/"result.json")))


def panel(t,tag,ref,loc,items):
    if not (loc/"settings.json").is_file():
        return
    setup=settings(loc.parent,ref,tag["panel"])
    assert setup==s.fetch(loc/"settings.json")
    starts={}
    receipts={}
    for v in VERSIONS:
        z=check(loc,v,items,tag,t,setup)
        if z is None:
            return
        starts[v],receipts[v]=z
    seal=sig([setup,receipts])
    results=[]
    proof={}
    n=len(HOLD if tag["panel"]=="earlier" else FRESH)
    for j in range(n):
        z=query(t,tag,items,loc,starts,receipts,seal,j)
        if z is not None:
            results.append(z[0])
            proof[str(j)]=z[1]
    if not (loc/"result.json").is_file():
        return
    assert len(proof)==n
    assert s.fetch(loc/"result.json")==dict(setup=sig(setup),openings=receipts,questions=proof)
    if tag["panel"]=="earlier":
        repeat(t,tag,ref,loc)
    old,new,mixed=(totals(t,tag,v,results,starts) for v in VERSIONS)
    n=new["matches"]
    assert old["matches"]==mixed["matches"]==n
    gain=new["delivered"]-max(old["delivered"],mixed["delivered"])
    allowed=int(new["lost_opening"]==0 and max(new["lost_"+k] for k in SAFE)<=1 and
             new["edits"]+new["stuck"]+new["early"]==0)
    complete=int(allowed and n>=12 and 4*new["both"]>=3*n and 10*new["delivered"]>=7*n
        and 4*new["strong"]>=3*new["delivered"] and 2*new["reverse"]>=n and 5*gain>=n
        and new["pinned"]>=22 and new["typed"]>=old["typed"])
    changes=0
    for a,b in zip(starts["active"],starts["prior"],strict=True):
        changes+=sum(a[k]!=b[k] for k in SAFE)
    entry=dict(**tag,**new,prior=old["delivered"],mixed=mixed["delivered"],individual=old["typed"],
              controls=changes,gain=gain,allowed=allowed,passed=complete)
    t["decisions"].append(entry)
    return entry


def evaluate(t,a,i,examples):
    root=folder(M,a,i)
    if not (root/"settings.json").is_file():
        return
    ref=base.folder(M,a,i)
    tag=dict(arm=a,seed=i)
    if not study(t,root,ref,tag):
        return
    scores=[panel(t,dict(**tag,panel=k),ref/"test",root/k,examples[k]) for k in PANELS]
    if not (root/"evaluated.json").exists():
        return
    assert s.fetch(root/"evaluated.json")=={p:digest(root/p/"result.json") for p in PANELS}
    a0,b0=scores
    t["joint"].append(dict(**tag,passed=a0["passed"]*b0["passed"],
         forecast=int(a0["delivered"]>a0["prior"] and a0["controls"]+b0["controls"]>0 and not b0["passed"])))


def emit():
    t=defaultdict(list)
    _,cases,stamp=prepare()
    assert stamp==LOCK
    for a in s.MODELS:
        for i in (1,2,3):
            evaluate(t,a,i,cases)
    print("HESITATER",len(t["fits"]),len(t["pairs"]),len(t["decisions"]),len(t["joint"]))
    for k,rows in t.items():
        for j in range(0,len(rows),820):
            report.output("hesitater_"+k+"_%02d.csv"%(1+j//820),rows[j:j+820])


if __name__=="__main__":
    emit()
