"""TELLTALE. Compare frozen interventions and verify original observations."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from telltale_run import (settings,folder,SIZE,TAGS,PAIR,CROSS,MODELS,ARMS,sig,digest,
    equivalent,check_origin,THRESHOLD)
from coda_cases import material
from coda_fit import SEAL
HOME=report.DATA


def fetch(p):
    return report.read(p.relative_to(HOME))


def rates(x,y):
    return dict(move=int(x["route"]!=y["route"]),gain=(1-x["right"])*y["right"],
                loss=x["right"]*(1-y["right"]),different=int(
                    (x["answer"],x["ended"])!=(y["answer"],y["ended"])))


def check(y,word):
    p=y["menu"]
    assert len(p)==4 and min(p)>=0 and max(p)<=1. and abs(sum(p)-1)<1e-5
    assert y["route"]==(p.index(max(p)) if max(p)>=THRESHOLD else 2)
    assert y["right"]==int(y["ended"] and y["answer"]==sig(word))


def paired(points,changes,a,b):
    eligible=int(points[a]["route"]==3 and points[b]["route"]==0)
    def reverses(k):
        left=changes[a][b+"_"+k]["route"]
        right=changes[b][a+"_"+k]["route"]
        return eligible*int(left==0 and right==3)
    return dict(ready=eligible,**{k:reverses(k) for k in CROSS})


def decide(totals):
    n=totals["ready"]
    positive=int(n>=12 and 4*totals["recent"]>=3*n and
                 4*(totals["recent"]-totals["parent"])>=n and totals["bank"]==0)
    return dict(**totals,passed=positive)


def condition(t,a,i,l,rows):
    target=folder(HOME,a,i,l)
    if not (target/"settings.json").is_file():
        return
    cfg=fetch(target/"settings.json")
    assert cfg==settings(HOME,a,i,l)
    original=HOME/("v2coda"+a+str(i))/l/"desk"
    old=fetch(original/"restart.json")["proof"]
    base=dict(arm=a,seed=i,lesson=l)
    checked={}
    joins=defaultdict(list)
    stats=defaultdict(list)
    for j,r in enumerate(rows):
        p=target/("case%02d.json"%j)
        if not p.is_file():
            continue
        q=fetch(p)
        assert q["setting"]==sig(cfg) and q["j"]==j
        checked[p.name]=digest(p)
        src=original/"held"/("turn%02d.json"%j)
        home=original/"held"/("first%02d.json"%j)
        trial=fetch(src)
        assert digest(src)==q["receipt"]==old["held"+str(j)]["turn"]
        assert digest(home)==trial["start"]==q["opening"]
        receipt=fetch(home)
        assert receipt["correct"]==q["correct"] and bool(receipt["saved"])==bool(q["saved"])
        points=q["points"]
        changed=q["changes"]
        ok=int(q["correct"] and q["same"] and q["quiet"] and q["stable"] and len(points)==3)
        assert bool(changed)==bool(ok)
        visit=dict(**base,case=j)
        info=dict(**visit,source=q["receipt"],verified=checked[p.name],
                  seconds=q.get("seconds",0.),eligible=ok,
                  **{k:q[k] for k in ("correct","saved","same","quiet","stable")})
        for name,y in points.items():
            check_origin(y,trial,name)
            check(y,r["replacement"] if name=="changed" else r["end"])
        if ok:
            assert set(changed)==set(TAGS)
            for key in TAGS:
                assert q["image"]==trial["entries"][key]["visible"]
                x=points[key]
                variants=changed[key]
                expected={"sham","zero"}
                for other in TAGS:
                    if other!=key and "own" in (key,other):
                        expected.update({other+"_"+kind for kind in CROSS})
                assert set(variants)==expected
                for how,y in sorted(variants.items()):
                    donor,_,k=how.rpartition("_")
                    check(y,r["replacement"] if key=="changed" else r["end"])
                    delta=equivalent(x,y,k)
                    extra=dict(**rates(x,y),delta=delta)
                    stats[k].append(extra)
                    t["trials"].append(dict(**visit,target=key,donor=donor or "self",
                        mode=k,from_route=x["route"],to_route=y["route"],
                        was=x["right"],now=y["right"],**extra,
                        **{"delta"+str(idx):abs(s-d) for idx,(s,d) in enumerate(
                            zip(x["menu"],y["menu"],strict=True))}))
            for one,two in PAIR:
                counts=paired(points,changed,one,two)
                joins[two].append(counts)
                info.update({two+"_"+k:z for k,z in counts.items()})
        t["visits"].append(info)
    end=target/"result.json"
    if not end.exists() or len(checked)!=SIZE:
        return
    assert fetch(end)==dict(setting=sig(cfg),proof=checked)
    for one,two in PAIR:
        tot=joins[two]
        k=("ready",*CROSS)
        sums={name:sum(d[name] for d in tot) for name in k}
        t["pairs"].append(dict(**base,opposite=two,planned=SIZE,eligible=len(tot),
            **decide(sums),receipt=digest(end)))
    for mode in ("sham","zero",*CROSS):
        group=stats[mode]
        assert len(group)==len(joins["changed"])*(4 if mode in CROSS else 3)
        t["totals"].append(dict(**base,mode=mode,n=len(group),
                **{k:sum(d[k] for d in group) for k in ("move","gain","loss","different")},
                maximum=max((d["delta"] for d in group),default=-1)))


def emit():
    if not any(HOME.glob("v2telltale*/paper/settings.json")):
        print("TELLTALE pending")
        return
    tests,_,_,stamp=material(HOME)
    assert sig(stamp)==SEAL
    out=defaultdict(list)
    for i in (1,2,3):
        for a in MODELS:
            for l in ARMS:
                condition(out,a,i,l,tests["held"])
    print("TELLTALE",len(out["visits"]),len(out["pairs"]))
    for name,rows in out.items():
        for j in range(0,len(rows),1800):
            report.output("telltale_"+name+"_%02d.csv"%(j//1800+1),rows[j:j+1800])


if __name__=="__main__":
    emit()
