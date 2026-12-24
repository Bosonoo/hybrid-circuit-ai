"""INRUSH. Inline data are integer vocabulary offsets into a training-only deck."""
from collections import defaultdict
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table

WAYS=("base","sham","normal","four","first")
ROLES=("job","tool","effect")


def group(t):
    by=defaultdict(list)
    for z in t["items"]:
        key=z["seed"],z["part"],z["arm"],z["context"],z["role"]
        by[key].append(z)
    summary={}
    def right(z,key):
        return tuple(int(z[key+q]==z["want"+q])for q in ROLES)
    for key,items in sorted(by.items()):
        i,part,a,ctx,r=key
        n=48 if part=="post"else 96
        assert len(items)==len(set(z["j"]for z in items))==n
        prior=list(map(lambda z:all(right(z,"base")),items))
        for way in WAYS:
            score=[right(z,way)for z in items]
            all3=[all(x)for x in score]
            q=dict(seed=i,part=part,arm=a,context=ctx,role=r,rule=way,n=n,
                   **{role:sum(x[k]for x in score)for k,role in enumerate(ROLES)},
                   triple=sum(all3),now=sum(x and not y for x,y in zip(all3,prior)),
                   lost=sum(y and not x for x,y in zip(all3,prior)),
                   rival=sum(z[way+"job"]==z["otherjob"]for z in items),
                   abstain=sum(z[way+"job"]==131 for z in items))
            assert q["triple"]==sum(prior)+q["now"]-q["lost"]
            summary[key+(way,)]=q
            t["summary"].append(q)
    for i in sorted({x[0]for x in by}):
        for a in ("twice","once","gru"):
            def cell(p,w):return summary[i,"post",a,p,-1,w]
            def gain(p,r,w="normal"):return cell(p,w)[r]-cell(p,"base")[r]
            gate="gru"if a=="gru"else"delayed"
            for way in ("normal","four","first"):
                clean,hello,other=[gain(k,"job",way)for k in ("clean","hello","other")]
                tool,effect=[gain("clean",r,way)for r in ("tool","effect")]
                omitted=gain("omit","triple",way)
                tests=[k for k in by if k[:3]==(i,"edit",gate)]
                assert len(tests)==18
                worst=min(summary[k+(way,)]["triple"]-summary[k+("base",)]["triple"]for k in tests)
                ok=int(clean>=12 and min(tool,effect)>=-2 and omitted<=2 and worst>=-2)
                t["decision"].append(dict(seed=i,arm=a,gate=gate,rule=way,job=clean,tool=tool,
                    effect=effect,prefix=hello,other=other,absent=omitted,min_edits=worst,screen=ok))


def check():
    assert not sys.flags.optimize
    get=lambda name:list(table("inrush",name))
    runs=get("runs")
    seeds={r["seed"]for r in runs}
    assert seeds and seeds<={1,2,3}and len(seeds)==len(runs)
    for r in runs:
        assert r["exam"]!=r["replay"]
        for k in ("exam","replay","proof","source","origin"):
            assert re.fullmatch("[a-f0-9]{64}",r[k])
    t=defaultdict(list)
    t["items"]=get("items")
    assert len(t["items"])==len(seeds)*(3*4*48+2*1728)
    found={}
    original={(x["seed"],x["arm"],x["j"]):x for x in table("secondpost","words")
              if x["arm"]in ("gru","delayed")}
    for z in t["items"]:
        assert z["seed"]in seeds
        assert re.fullmatch("[a-f0-9]{24}",z["receipt"])
        for r in ROLES:
            gold=z["want"+r],z["other"+r]
            assert min(gold)>=0 and max(gold)<131
            key=z["part"],z["j"],r
            assert found.setdefault(key,gold)==gold
            assert z["base"+r]==z["sham"+r]
            assert all(-2<=z[way+r]<=131 for way in WAYS)
            if z["part"]=="edit":assert original[z["seed"],z["arm"],z["j"]][r]==z["base"+r]
            for way in WAYS:assert abs(z[way+r+"gap"])<10**10
    group(t)
    for name in ("summary","decision"):
        assert t[name]==get(name)
    assert len(t["decision"])==9*len(runs)
    print("INRUSH",len(runs),len(t["items"]),[x for x in t["decision"]if x["arm"]=="twice"and x["rule"]=="normal"])


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    check()
