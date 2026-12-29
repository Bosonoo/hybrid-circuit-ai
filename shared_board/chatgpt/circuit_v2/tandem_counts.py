"""TANDEM. Verify exposures and compare guided and unassisted behaviour from receipts."""
from pathlib import Path
from itertools import product
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from forestage_trials import tests,old,pin,course
from loom_counts import rows,buckets
RAW=("runs","items","guided","packs")
MODELS=("rail","causal")
COURSES=course.ARMS
ARMS=tuple(c+"_"+m for c,m in product(COURSES,MODELS))
SETS=("study","new")
PANELS=("direct","reword","cancel")
FIELDS=("ready","missed_stops","quiet","ended","pieces","words","raw","eligible","follow","mentions",
        "reuse","legacy","copied","extra_pair","extra_all")


def progress():
    result={}
    steps=buckets(rows("steps","tandem"),"seed","course","model")
    for u in rows("fits","tandem"):
        key=(u["seed"],u["course"],u["model"])
        g=steps.pop(key)
        assert pin(g)==u["checksum"]and u["update"]==len(g)in (110,640)
        assert u["parameters"]==51788800 and u["replay"]==(10 if len(g)==640 else 0)
        assert u["state"]==g[-1]["weights"]
        assert [z["j"]for z in g]==list(range(1,len(g)+1))
        assert all(u[k]==sum(z[k]for z in g)for k in ("ticks","pieces","live","hits","common","attention"))
        assert sum(u["pieces"]for u in g)>0 and u["hits"]<=u["pieces"]
        for z in g:
            assert z["common"]==2*(z["ticks"]*12*10*640**2+z["pieces"]*4096*640)
            assert z["attention"]==int(key[2]=="causal")*4*12*640*z["ticks"]**2//8
            assert 0<=z["hits"]<=z["pieces"]and z["norm"]>0
        assert key not in result
        result[key]=u,g
    assert result and not steps
    for (i,c,a),(u,g)in result.items():
        for (j,k,b),(v,t)in result.items():
            if i!=j:continue
            assert u["legal"]==v["legal"]and u["common_start"]==v["common_start"]
            if c==k:assert all(y["samples"]==z["samples"]for y,z in zip(g,t))
            if a==b:assert u["initial"]==v["initial"]
            if u["replay"]and v["replay"]:
                assert all(u[f]==v[f]for f in ("ticks","live","pieces","ordinary","common"))
    return result


def recover(table):
    fits=progress()
    out=[];diagnostics=[]
    indices={z["seed"]for z in table["packs"]}
    assert indices and len(indices)==len(table["packs"])
    assert all({v["seed"]for v in table[k]}==indices for k in RAW)
    for rec in table["packs"]:
        i=rec["seed"]
        data=[q for q in table["items"]if q["seed"]==i]
        assert pin(data)==rec["source"]and len(data)==len(ARMS)*144
        links={}
        for r in data:
            if r["card"]:
                assert links.setdefault(r["card"],r["signature"])==r["signature"]
                assert r["story"]and r["pieces"]and r["signature"]!="none"
            else:assert r["signature"]=="none"and not(r["story"]and r["pieces"])
        assert sorted(links)==list(range(1,rec["n"]+1))and len(set(links.values()))==len(links)
        history=buckets(data,"arm","family","panel")
        runs=[r for r in table["runs"]if r["seed"]==i]
        assert [u["arm"]for u in runs]==list(ARMS)
        for u in runs:
            arm=u["arm"]
            course_id,m=arm.split("_")
            fit,study=fits[i,course_id,m]
            assert fit["state"]==u["model"]and fit["replay"]==10
            assert u["clock"]>0 and bool(u["work"])==bool(u["peak_kv"])==(m=="causal")
            g=[r for r in table["guided"]if r["seed"]==i and r["arm"]==arm]
            assert u["guided"]==pin(g)
            expected=[(j,k)for j in range(1,641)if course.extra(j)for k in (0,1)]
            assert len(g)==480 and [(r["step"],r["branch"])for r in g]==expected
            tags=dict(seed=i,arm=arm)
            for block,grp in (("all",g),("changed",[x for x in g if x["step"]in course.plan(i)]),
                              ("retained",[x for x in g if x["step"]not in course.plan(i)])):
                assert len(grp)in (480,336,144)
                pair=lambda k:sum(x[k]*y[k]for x,y in zip(grp[::2],grp[1::2],strict=True))
                diagnostics.append(dict(**tags,subset=block,n=len(grp),
                    **{k:sum(q[k]for q in grp)for k in ("first","paired","tied","logp","alternative","shared")},
                    paired_both=pair("paired"),first_both=pair("first")))
            for f,p in product(SETS,PANELS):
                batch=history[arm,f,p]
                lesson=(tests if f=="new"else old.play)(p)
                assert len(batch)==len(lesson)==24
                for j,(r,q)in enumerate(zip(batch,lesson,strict=True)):
                    assert r["j"]==q["j"]==j and r["request"]==pin(q)
                    assert r["entry"]==history[arm,f,"direct"][j]["entry"]
                    assert r["story"]==int(p!="cancel")
                    assert r["eligible"]==int(r["ready"]and r["ended"]and not r["raw"]and
                        r["follow"]and (bool(r["pieces"])if r["story"]else r["quiet"]))
                out.append(dict(**tags,family=f,panel=p,n=len(batch),
                     **{z:sum(x[z]for x in batch)for z in FIELDS},
                     answered=sum(bool(r["pieces"])for r in batch),
                     different=sum(r["response"]!=s["response"]for r,s in zip(batch[::2],batch[1::2]))))
    return dict(panels=out,practice=diagnostics)


def verify():
    x={k:list(rows(k,"tandem"))for k in RAW}
    for k,u in recover(x).items():assert u==list(rows(k,"tandem"))
    for r in rows("panels","tandem"):
        if r["panel"]=="direct":print("TANDEM",r["seed"],r["arm"],r["family"],r["eligible"],r["mentions"])


if __name__=="__main__":verify()
