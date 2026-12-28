"""INSCRIPTION. Recount every competing write using only anonymous tables."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import placardr_cases as c
from placardr_cases import pin
from loom_counts import buckets,rows
from switchplate_counts import changed

PANELS=tuple(k for k in c.PANELS if k=="original_split"or k.startswith("later_"))
MODES=("normal","protect","open","both","primary","none","prune","prune_protected","exact","exact_protected")
FIELDS=("tool","actor","site","internal","other","swap","joint","later","whole","cast","opposite","address","survives")
STRENGTH=("primary","press","hold","raw","raw_other","direct","direct_other","minimum","strong")
assert len(PANELS)==15


def total(runs,items,contacts):
    old={r["seed"]:r for r in rows("runs","placardr")}
    prior={(r["seed"],r["panel"],r["j"]):r for r in rows("items","placardr")if r["mode"]=="knee"and r["panel"]in PANELS}
    facts=buckets(contacts,"seed")
    data=buckets(items,"seed")
    assert len(runs)==len(facts)==len(data)>0
    choices=[];summary=[];comparisons=[];gate=[]
    for h in runs:
        i=h["seed"];base=old[i]
        assert h["reference"]==base["exam"]and h["model"]==base["model"]and h["deck"]==base["deck"]
        assert pin(data[i,])==h["items"]and pin(facts[i,])==h["contacts"]
        cases=buckets(data[i,],"mode","panel")
        strengths=buckets(facts[i,],"panel")
        assert len(data[i,])==720*len(MODES)and len(facts[i,])==720
        for p in PANELS:
            g=strengths[p,]
            assert [r["j"]for r in g]==list(range(48,96))
            for r in g:
                snap=prior[i,p,r["j"]]
                assert all(snap[k]==r[k]for k in ("prompt","before","anchor"))
                assert 0<=r["minimum"]<=1000000 and 0<=r["direct"]<=r["raw"]+1<=2000002
                assert r["strong"]in (0,1)
            choices.append(dict(seed=i,panel=p,n=len(g),**{k:round(sum(x[k]for x in g)/(1 if k=="strong"else len(g)))for k in STRENGTH}))
            for m in MODES:
                u=cases[m,p]
                assert [r["j"]for r in u]==list(range(48,96))
                for r in u:
                    assert all(r[k]in (0,1)for k in FIELDS)
                    assert r["internal"]==r["tool"]*r["actor"]*r["site"]and r["joint"]==r["swap"]*r["internal"]
                    assert r["address"]==r["cast"]*r["opposite"]
                    if m=="normal":
                        v=prior[i,p,r["j"]]
                        assert all(v[k]==r[k]for k in ("tool","actor","site","internal","other","swap","later","whole","answer","after","anchor"))
                if m!="normal":
                    for k in ("internal","joint","later","address","swap"):
                        comparisons.append(dict(seed=i,mode=m,panel=p,key=k,**changed(cases["normal",p],u,k)))
                summary.append(dict(seed=i,mode=m,panel=p,n=len(u),**{k:sum(v[k]for v in u)for k in FIELDS}))
        for m in MODES:
            g=[v for p in PANELS for v in cases[m,p]]
            ref=[v for p in PANELS for v in cases["normal",p]]
            d=changed(ref,g,"internal")
            lost=changed(ref,g,"later")["spoils"]
            low=min(sum(r["joint"]for r in cases[m,p])for p in PANELS)
            gate.append(dict(seed=i,mode=m,**d,**{k:sum(v[k]for v in g)for k in ("joint","later","address","whole","survives")},
                weakest=low,lost=lost,strong=int(d["repairs"]>=24 and max(d["spoils"],lost)<=6),
                robust=int(low>=40 and sum(v["joint"]for v in g)>=648)))
    return dict(writes=choices,summary=summary,changes=comparisons,gate=gate)


def verify():
    data=total(*(list(rows(k,"inscription"))for k in ("runs","items","contacts")))
    for k,g in data.items():assert list(rows(k,"inscription"))==g,k
    for v in data["gate"]:print("INSCRIPTION",v)


if __name__=="__main__":verify()
