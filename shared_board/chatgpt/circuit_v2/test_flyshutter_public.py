"""FLYSHUTTER. Recalculate all held effects and the state identity checks."""
from collections import defaultdict
from pathlib import Path
import sys,re,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
from test_flycontact_public import labels,measure,truth
from flyvault_cases import build

MATCH={"constant":("pauses","early","begin"),"alternating":("both","late"),"end":("low",)}
NAMES=set(MATCH)|{n for v in MATCH.values()for n in v}


def grade(t):
    code=lambda q:(q["seed"],q["arm"])
    whole=lambda q:(*code(q),q["panel"])
    gold=truth([v[:2]for v in build(96)])
    ans,marks=labels(t,whole)
    root={}
    choices={}
    entries={}
    for z in t["runs"]:
        i,a=k=code(z)
        assert i in (1,2,3)and a in ("slots","tied")and k not in root
        assert z["cut"]==101
        assert all(re.fullmatch("[0-9a-f]{64}",z[j])for j in ("model","parent","scripts","exam","replay"))
        root[k]=z
    worlds={}
    for q in t["panels"]:
        idx=whole(q)
        i,a,k=idx
        assert k in NAMES and (i,a)in root and idx not in entries
        v=marks.pop(idx)
        assert len(v)==97 and worlds.setdefault(k,q["inputs"])==q["inputs"]
        raw=ans.pop(idx)
        result=measure(gold,raw,v)
        assert result["never"]==q["never"]
        assert all(re.fullmatch("[0-9a-f]{64}",q[j])for j in
                 ("states","current","inputs","restart","suffix","trace","choices"))
        assert math.isfinite(float(q["loss"]))
        hit=[y==z for y,z in zip("".join(raw),"".join(gold))]
        choices[idx]=hit
        entries[idx]=q
        t["scores"].append(dict(seed=i,arm=a,panel=k,**result,
                 first=next((x["j"]for x in v if x["first"]),-1),
                 mistakes=sum(b["drop"]for b in v),recovered=sum(b["gain"]for b in v)))
    assert not ans and not marks and len(root)*9==len(entries)
    for i,a in root:
        exact=1
        for u,names in MATCH.items():
            left=entries[i,a,u]
            for k in names:
                right=entries[i,a,k]
                z={j:int(left[j]==right[j])for j in ("states","current","choices")}
                assert choices[i,a,u]==choices[i,a,k]or not z["choices"]
                exact*=min(z.values())
                t["matches"].append(dict(seed=i,arm=a,source=u,panel=k,**z))
        first=choices[i,a,"constant"]
        for k in sorted(NAMES):
            later=choices[i,a,k]
            gained=sum(v and not u for u,v in zip(first,later))
            lost=sum(u and not v for u,v in zip(first,later))
            assert sum(later)-sum(first)==gained-lost
            t["changes"].append(dict(seed=i,arm=a,panel=k,before=sum(first),after=sum(later),
                            gained=gained,lost=lost,net=gained-lost))
            if k=="alternating":
                t["decision"].append(dict(seed=i,arm=a,exact=exact,damaged=lost,repaired=gained,substantial=int(lost>=12)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    parent={(v["seed"],v["arm"]):v["repeat"]for v in table("flyvault","fits")if v["route"]=="store_pair"}
    for k in ("runs","panels","groups","turns"):t[k]=list(table("flyshutter",k))
    for z in t["runs"]:assert parent[z["seed"],z["arm"]]==z["parent"]
    grade(t)
    for k in ("scores","changes","matches","decision"):assert t[k]==list(table("flyshutter",k)),k
    print("FLYSHUTTER",len(t["runs"]),t["decision"])


if __name__=="__main__":check()
