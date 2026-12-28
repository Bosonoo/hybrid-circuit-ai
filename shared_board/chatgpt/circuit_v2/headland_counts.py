"""HEADLAND. Earlier gates unchanged, then a disjoint comparison of new clause families."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import switchman_counts as old
from switchman_counts import (rows,buckets,pairs,KEYS,FIELDS,select,INFO,SAFE,summarize)
from headland_cases import block,manifest,ARMS,ALL,STYLES,w,label

BASE="switchman"


def total(runs,steps,items,safety):
    raw=list(rows("runs",BASE))
    port=buckets(raw,"seed","arm")
    deck=manifest()
    normal=old.manifest()
    assert all(p["deck"]==deck for p in runs)
    for r in runs:
        prior,=port[r["seed"],r["arm"]]
        assert (r["parent"],r["reader"],r["params"])==(prior["parent"],prior["reader"],prior["params"])
        assert r["start"]==prior["start"]and r["order"]==prior["order"]
        if r["arm"]!="register":assert r["course"]!=prior["course"] and r["words"]>0
    # Apply the frozen decision rules on the original slice only.
    normal_runs=[dict(p,deck=normal)for p in runs]
    inherited=[p for p in items if p["deck"]!="remote"]
    safety_first=[p for p in safety if p["deck"]!="remote"]
    out=old.total(normal_runs,steps,inherited,safety_first)
    xs=buckets(items,*KEYS)
    ys=buckets(safety,*KEYS)
    assert set(xs)==set(ys)and len(xs)==180
    first=list(rows("items",BASE))
    before=buckets(first,*KEYS)
    all_pairs=buckets(out["pairs"],*KEYS)
    earlier=buckets(rows("gate",BASE),"seed","arm")
    current=buckets(out["gate"],"seed","arm")
    summary=buckets(out["summary"],"seed","arm")
    checks=buckets(out["controls"],"seed","arm")
    out.update(remote=[],extended=[],changes=[],course=[],entry=[])
    admitted=0
    for i in (1,2,3):
        for a in ALL:
            tag=dict(seed=i,arm=a)
            prev,=earlier[i,a]
            now,=current[i,a]
            stats=summary[i,a]
            ready=all(v["strict"]>=12 for v in stats if v["deck"]=="further"and v["depth"]==4)
            kept=all(v["lost"]<=2 for v in stats if v["style"]=="familiar"and v["depth"]==4)
            admitted+=int(a=="bound"and ready and kept)
            extra=[]
            risk=[]
            for panel,depths in old.DEPTHS.items():
                for d in depths:
                    x=xs[i,a,panel,d]
                    ref=before[i,a,panel,d]
                    assert len(x)==len(ref)==384
                    for u,r in zip(x,ref,strict=True):
                        assert all(u[k]==r[k]for k in ("j","test","person","target","at","possible","term"))
                        if a=="register":assert u==r
                    for t in range(2):
                        sl=slice(192*t,192*(t+1))
                        b=pairs(ref[sl]);c=pairs(x[sl])
                        out["changes"].append(dict(**tag,deck=panel,depth=d,style=STYLES[panel][t],
                           old=sum(b),current=sum(c),gains=sum(p>q for p,q in zip(c,b)),
                           losses=sum(p<q for p,q in zip(c,b))))
            for d in w.CHALLENGE:
                h=dict(**tag,deck="remote",depth=d)
                x=xs[i,a,"remote",d];y=ys[i,a,"remote",d]
                ref=xs[i,"register","remote",d]
                ref_flags=ys[i,"register","remote",d]
                assert len(x)==384 and [p["j"]for p in y]==list(range(96))
                assert all(p["snapshot"]==q["snapshot"]for p,q in zip(y,ref_flags))
                for num,r in enumerate(x):
                    k,j=divmod(num,96)
                    line=block("remote",d)[j][1][k]
                    assert r["test"]==k and r["j"]==j and r["term"]==label(line,2+k%2)
                    assert not r["choice"]or r["op"]==k%2+2
                    assert not r["person"]or r["at"]==r["target"]
                    assert all(r[key]==ref[num][key]for key in ("person","target","at","possible"))
                values=[pairs(x[:192]),pairs(x[192:])]
                for t,style in enumerate(STYLES["remote"]):
                    sl=slice(t*192,t*192+192)
                    o=summarize(x[sl],h,style,ref[sl],ref[sl])
                    del o["over_sham"],o["under_sham"]
                    o["scope"]=sum(q["cue"]==q["term"]for q in x[sl])
                    o["together"]=sum(a0*b0 for a0,b0 in zip(*values))
                    extra.append(o)
                risk.append(dict(**h,n=96,**{k:sum(r[k]for r in y)for k in ("kept","opening","cancel","absent","mute")}))
            out["remote"]+=extra
            out["extended"]+=risk
            losses=sum(v["losses"]for v in out["changes"]if v["seed"]==i and v["arm"]==a and v["deck"]=="distant")
            gain=now["distant"]-prev["distant"]
            advance=gain>=12 and losses<=4 and now["misses"]<=prev["misses"]and now["unknown"]<=prev["unknown"]
            clean=min(q[k]for q in risk+checks[i,a]for k in ("kept","opening","cancel","absent"))
            new_ok=all(q["strict"]>=(12 if q["depth"]==4 else 10)for q in extra)
            out["course"].append(dict(**tag,prior=prev["distant"],distant=now["distant"],gain=gain,losses=losses,
                fresh=now["fresh"],misses=now["misses"],change=now["misses"]-prev["misses"],unknown=now["unknown"],
                delta=now["unknown"]-prev["unknown"],remote=sum(q["strict"]for q in extra),
                worst=min(q["strict"]for q in extra),twins=sum(q["together"]for q in extra[::2]),
                least=clean,progress=int(advance),new=int(new_ok),base=now["passed"],
                passed=int(now["passed"]and new_ok and advance and clean>=92),spoken=int(ready and kept)))
    out["entry"]=[dict(ok=admitted,seeds=3,admit=int(admitted>=2))]
    return out


def verify():
    t=total(*(list(rows(k,"headland"))for k in FIELDS))
    for k,v in t.items():assert list(rows(k,"headland"))==v,k
    for r in t["course"]:
        if r["arm"]=="bound":print(r)
    print("HEADLAND",t["entry"])


if __name__=="__main__":verify()
