"""FARTHREAD. Integrity and counts for the pre-softmax and final address screens."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from farthread_cases import ARMS,KINDS,PAIRED,rows as problems
from loom_counts import rows,buckets
PORTS=("parent",*ARMS)
SUM=("a","b","score","q1","q2","address","reversed","same")


def summarize(data):
    table=defaultdict(list)
    packs=buckets(data["fits"],"seed","arm")
    items=buckets(data["sites"],"seed","arm")
    assert packs and packs.keys()==items.keys()
    for i in sorted({i for i,a in packs}):
        tasks=list(problems(i))
        common=packs[i,"parent"][0]
        candidates=[]
        for arm in PORTS:
            fit,=packs[i,arm]
            parent,=[v for v in rows("runs","patchwork")if v["seed"]==i and v["arm"]=="mixed"]
            assert fit["writer"]==parent["model"] and fit["exam"]==parent["exam"]
            if arm!="parent":
                candidates.append(fit)
                assert fit["replay"]==10 and fit["steps"]==1280 and fit["word"]==3584
                assert fit["total"]==parent["parameters"]+8576
            else:assert fit["total"]==parent["parameters"]and fit["replay"]==fit["steps"]==0
            g=items[i,arm]
            assert len(g)==96
            for (panel,j,one,two,blind),r in zip(tasks,g,strict=True):
                assert (r["panel"],r["j"],r["kind"],r["same"])==(panel,j,one[0],blind)
                assert r["score"]==r["a"]*r["b"] and r["address"]==r["q1"]*r["q2"]
                assert r["reversed"]>=r["score"]
                if blind and arm!="long":
                    assert abs(r["drift"])<=100 and not r["score"]
            for (panel,kind),group in buckets(g,"panel","kind").items():
                stat={k:sum(q[k]for q in group)for k in SUM}
                table["preference"].append(dict(seed=i,arm=arm,panel=panel,kind=kind,n=len(group),
                    **stat,both_blind=sum(q["same"]*q["score"]for q in group),
                    max_change=max(abs(q["drift"])for q in group if q["same"])if stat["same"]else 0))
        assert all(candidates[0][k]==candidates[1][k]for k in
                   ("batch","selection","initial","input_hash","word","anchor","unique","source"))
        assert all(v["deck"]==common["deck"]for v in candidates)
        for panel in KINDS:
            for kind in (PAIRED if panel!="bridged"else ("choose",)):
                parts=[[r for r in items[i,a]if (r["panel"],r["kind"])==(panel,kind)]for a in PORTS]
                n=24 if panel=="bridged"else 12
                assert all(len(v)==n for v in parts)
                for flag in ("score","address"):
                    baseline,local,wide=[sum(x[flag]for x in y)for y in parts]
                    gains=sum(r[flag]>q[flag]for q,r in zip(*parts[1:],strict=True))
                    losses=sum(r[flag]<q[flag]for q,r in zip(*parts[1:],strict=True))
                    assert gains-losses==wide-local
                    ok=int(wide>=18 and wide-local>=12)if n==24 else (int(wide>=6)if kind!="able"else -1)
                    table["gates"].append(dict(seed=i,panel=panel,kind=kind,measure=flag,n=n,parent=baseline,
                            local=local,wide=wide,gains=gains,losses=losses,met=ok))
    return table


def verify():
    t={k:list(rows(k,"farthread"))for k in ("fits","sites")}
    r=summarize(t)
    for k,v in r.items():assert list(rows(k,"farthread"))==v
    print("FARTHREAD",len(t["fits"]),"profiles",len(t["sites"]),"pair measurements")
    for q in r["gates"]:
        if q["panel"]=="bridged":print(q["seed"],q["measure"],q["parent"],q["local"],q["wide"],q["met"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    verify()
