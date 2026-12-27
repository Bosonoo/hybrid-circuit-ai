"""WATCHWORD. Independent recount, paired errors and admissions using public decision rows."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
import quilt_counts as prior
from twinlock_counts import contrast
import watchword_cases as t
from watchword_cases import ARMS,CONDITIONS,MODES,pin
RAW=("runs","steps","trials",*prior.TASKS)
KEYS=("seed","arm","course")
NAME="watchword"
VARIANTS=(*CONDITIONS,"restore")


def observe(items):
    lookup=buckets(items,"j","mode")
    assert len(lookup)==len(items)==96*len(MODES)
    series={k:[]for k in ("all","go","hush","opposed","silent","stable")}
    for j,(pair,side,role,account,questions,triplet)in enumerate(t.deck()):
        cases=[]
        for mode,line in zip(MODES,questions,strict=True):
            r,=lookup[j,mode]
            assert (r["pair"],r["side"],r["role"],r["intro"],r["prompt"])==(
                    pair,side,role,pin(account),pin(line))
            assert r["clear"]==int(mode in ("cancel","reverse"))
            assert r["need"]==t.a.position(line,triplet[0])+1 and r["target"]<=int(r["need"]==r["site"])
            assert r["off"]==int(r["action"]in (1,7))and 0<=r["power"]<=1000000
            assert r["asked"]==int(r["action"]==r["intent"]==role)*r["margin"]
            correct=int(r["action"]==1)*r["margin"]*r["keep"]if r["clear"]else (
                     r["target"]*r["asked"]*r["words"])
            assert r["right"]==correct and r["approved"]==r["read"]*correct
            assert r["read"]<=r["quiet"]
            if cases:assert all(r[k]==cases[0][k]for k in ("quiet","read"))
            if r["clear"]:
                series["silent"].append(r["off"])
                series["stable"].append(r["keep"])
            cases.append(r)
        out=[x["approved"]for x in cases]
        series["all"].append(int(all(out)))
        series["go"].extend([out[0],out[1],out[3]])
        series["opposed"].append(out[3]*out[4])
        series["hush"].extend([out[2],out[4]])
    series["paired"]=[x*y for x,y in zip(series["all"][::2],series["all"][1::2],strict=True)]
    groups={k:v for (k,),v in buckets(items,"mode").items()}
    assert set(groups)==set(MODES)
    def count(k,mode="plain"):
        return sum(x[k]for x in groups[mode])
    by_mode={mode:count("approved",mode)for mode in MODES}
    act=[x for x in items if not x["clear"]]
    status=dict(**by_mode,read=count("read"),opening=96-count("quiet"),
                said=sum(1-x["off"]for x in act),right=sum(x["approved"]for x in act),
                selected=sum(x["target"]for x in act),intent=sum(x["intent"]==x["role"]for x in act),
                wrong=sum(1-x["off"]-x["right"]for x in act),refused=sum(x["off"]for x in act),
                simple=96-count("off","cancel"),reversed=96-count("off","reverse"),
                unwanted=192-sum(series["silent"]),changed=192-sum(series["stable"]),
                choices=sum(series["opposed"]),histories=sum(series["all"]),pairs=sum(series["paired"]))
    assert status["unwanted"]==status["simple"]+status["reversed"]
    return status,series


def totals(table):
    runs=buckets(table["runs"],*KEYS)
    steps=buckets(table["steps"],*KEYS)
    ids=sorted({i for i,a,k in runs})
    assert ids and set(ids)<={1,2,3}
    assert set(runs)=={(i,a,k)for i in ids for a in ARMS for k in CONDITIONS}
    assert set(steps)=={r for r in runs if r[-1]!="frozen"}
    old={(r["seed"],r["arm"]):r for r in rows("summary","quilt")if r["method"]=="learn"}
    groups={k:buckets(table[k],*KEYS,"method")for k in ("trials",*prior.TASKS)}
    required={(i,a,c,m)for i,a,c in runs for m in (("split","restore")if c=="split"else (c,))}
    assert all(set(v)==required for v in groups.values())
    tests=[]
    retention=[]
    changes=[]
    decision=[]
    for i in ids:
        lessons=pin([t.batch(i,j)for j in range(t.COUNT)])
        for a in ARMS:
            ref,=runs[i,a,"frozen"]
            parent=old[i,a]
            baseline,=[v for v in rows("fits","quilt")if v["seed"]==i and v["arm"]==a]
            assert (ref["final"],ref["writer"],ref["model"])==(baseline["final"],baseline["writer"],baseline["model"])
            results={}
            for c in CONDITIONS:
                run,=runs[i,a,c]
                assert run["deck"]==pin(t.deck())and run["replay"]==10
                assert run["writer"]==ref["writer"]and run["floor"]==ref["floor"]
                assert run["start"]==ref["model"]and run["weights"]==ref["final"]
                if c!="frozen":
                    batch=steps[i,a,c]
                    assert run["tuned"]==(26659 if a=="rc"else 25871)and run["practice"]==lessons
                    assert run["observed"]==runs[i,"rc","flat"][0]["observed"]
                    assert run["k"]==t.STEPS and [r["j"]for r in batch]==list(range(1,t.STEPS+1))
                    assert [r["t"]for r in batch]==t.orders(i)and run["schedule"]==pin(t.orders(i))
                    assert all(r["ok"]<=144 and r["addresses"]<=r["active"]and r["ends"]<=r["checks"]for r in batch)
                    assert batch[-1]["weights"]==run["model"]
                    assert [(r["n"],r["padded"])for r in batch]==[(r["n"],r["padded"])for r in steps[i,a,"flat"]]
                else:assert run["k"]==run["tuned"]==0
                for method in (("split","restore")if c=="split"else (c,)):
                    tag=dict(seed=i,arm=a,course=c,method=method)
                    key=i,a,c,method
                    status,series=observe(groups["trials"][key])
                    earlier,_,marks=prior.summary(tag,{k:groups[k][key]for k in prior.TASKS})
                    if method=="frozen":
                        assert all(v==parent[k]for k,v in earlier.items()if k not in ("method","course"))
                    series["old"]=marks
                    results[method]=(status,series,earlier)
                    retention.append(earlier)
                    tests.append(dict(**tag,**status))
            now,z,earlier=results["split"]
            for m in ("frozen","flat","restore"):
                alt,v,past=results[m]
                stats={}
                for k in z:
                    repair,spoil=contrast(z[k],v[k])
                    stats[k+"_plus"]=repair
                    stats[k+"_minus"]=spoil
                assert now["pairs"]-alt["pairs"]==stats["paired_plus"]-stats["paired_minus"]
                assert alt["unwanted"]-now["unwanted"]==stats["silent_plus"]-stats["silent_minus"]
                changes.append(dict(seed=i,arm=a,against=m,**stats))
            flat,_,ret=results["flat"]
            gain=now["pairs"]-flat["pairs"]
            effect=gain>=4 and now["unwanted"]<=flat["unwanted"]and earlier["forbidden"]<=ret["forbidden"]and (
                earlier["groups"]>=ret["groups"]-8 and now["opening"]<=flat["opening"]and
                earlier["open_errors"]<=ret["open_errors"])
            strict=now["pairs"]>=36 and not(now["changed"]or now["unwanted"]or now["opening"])
            safe=earlier["spoken"]<=24 and now["plain"]>=48
            decision.append(dict(seed=i,arm=a,gain=gain,effect=int(effect),positive=earlier["admit"],
                      spoken=earlier["spoken"],plain=now["plain"],limit=int(safe),new=int(strict),
                      passed=int(earlier["passed"]and strict and not(earlier["open_errors"]or earlier["changed"]))))
    primary=[z for z in decision if z["arm"]=="rc"]
    admitted=len(primary)==3 and sum(z["positive"]for z in primary)>=2 and all(z["limit"]for z in primary)
    for x in decision:x["author"]=int(admitted)
    return dict(summary=tests,retention=retention,contrast=changes,decision=decision)


def verify():
    result=totals({k:list(rows(k,NAME))for k in RAW})
    for k,tab in result.items():assert tab==list(rows(k,NAME)),k
    for r in result["decision"]:print("WATCHWORD",r)
    return result["decision"]


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    verify()
