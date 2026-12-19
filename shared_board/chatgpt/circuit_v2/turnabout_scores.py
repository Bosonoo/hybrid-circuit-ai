"""Score roles before attempting a visual keyboard. The evaluator never steers."""
from pathlib import Path
import re
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from turnabout_cases import pairs,copy,ROLES,SPLIT,LIMIT,STEMS,stamp


def response(y,gold):
    s=y["text"].strip()
    done=y["reason"]=="end"
    return dict(exact=int(done and s==gold.lower()),end=int(done),
                correct=int(done and re.fullmatch(re.escape(gold)+r"[.!?]?",s,re.I) is not None))


def best(v):
    assert len(v)==3 and all(math.isfinite(a) and a<=0 for a in v)
    return v.index(max(v)) if v.count(max(v))==1 else -1


def joint(rows):
    assert len(rows)==6
    directions=[]
    answer=[]
    for i in range(2):
        a,b=rows[i],rows[i+3]
        assert a["target"]==b["target"]^1 and a["reverse"]!=b["reverse"]
        def advantage(u):
            return u["names"][a["target"]]-u["names"][b["target"]]
        change=advantage(a)-advantage(b)
        directions.append(change)
        answer.append(int(a["choice"] and b["choice"]))
    return dict(free=int(all(r["correct"] for r in rows)),choice=int(all(r["choice"] for r in rows)),
                nonmoving=int(rows[2]["correct"] and rows[5]["correct"]),
                moves_both=int(all(rows[k]["correct"] for k in (0,1,3,4))),
                sign=sum(q>0 for q in directions),zero=sum(q==0 for q in directions),
                both=sum(answer),gain0=round(directions[0],6),gain1=round(directions[1],6))


def evaluate(info,meta):
    name=info["run"]
    assert name[:-1] in STEMS and int(name[-1])==meta["plan"]["config"]["seed"]
    assert info["weights"]==meta["progress"][-1]["sha256"] and info["updates"]==0
    assert info["cases"]==stamp() and info["stop"]==LIMIT and info["temperature"]==0 and not info["claims_device"]
    assert len(info["audits"])==8 and sum(r["verified"] for r in info["audits"])==2
    assert all(not t.get("changed") and not t.get("gap") for t in info["audits"])
    assert len(info["answers"])==384 and len(info["copy"])==32
    results,groups,controls=[],[],[]
    for (pool,j,label,form,_),y in zip(copy(),info["copy"],strict=True):
        controls.append(dict(run=name,pool=pool,topic=j,form=form,**response(y,label)))
    raw=iter(info["answers"])
    for group in pairs():
        together=[]
        for visit in group:
            pool=visit["group"]
            for j,k in enumerate(ROLES):
                one=next(raw)
                target=visit["choices"].index(visit["gold"][j])
                pick=best(one["names"])
                row=dict(run=name,pool=pool,topic=visit["topic"],form=visit["form"],
                         reverse=int(visit["reverse"]),role=k,target=target,rank=pick,
                         choice=int(target==pick),**response(one["word"],visit["gold"][j]))
                results.append(dict(row,**{"logp"+str(i):round(a,6) for i,a in enumerate(one["names"])}))
                together.append(dict(row,names=one["names"]))
        groups.append(dict(run=name,pool=pool,topic=visit["topic"],form=visit["form"],**joint(together)))
    detail=[]
    for pool in SPLIT:
        x=[r for r in results if r["pool"]==pool]
        g=[r for r in groups if r["pool"]==pool]
        cs=[r for r in controls if r["pool"]==pool]
        v=dict(run=name,pool=pool,seed=int(name[-1]),n=len(x),n_copy=len(cs),n_pairs=len(g),
               copy=sum(d["correct"] for d in cs),raw_copy=sum(d["exact"] for d in cs),
               **{k:sum(d[k] for d in x) for k in ("correct","exact","end","choice")},
               **{k:sum(d["correct"] for d in x if d["role"]==k) for k in ROLES},
               complete=sum(d["free"] for d in g),ranked=sum(d["choice"] for d in g),
               sign=sum(d["sign"] for d in g),ties=sum(d["zero"] for d in g),
               both=sum(d["both"] for d in g))
        v.update({"paired"+str(form):sum(d["free"] for d in g if d["form"]==form) for form in range(4)})
        assert (len(x),len(g),len(cs))==(192,32,16)
        v["gap"]=round((v["choice"]-v["correct"])/len(x),6)
        v.update(weights=info["weights"],deck=stamp(),seconds=round(info["seconds"],3))
        detail.append(v)
    good=(sum(v["copy"] for v in detail)>=.9*32 and all(v["complete"]>=.8*32 for v in detail)
          and all(sum(v["paired"+str(j)] for v in detail)>=.7*16 for j in range(4)))
    for a in detail:
        a["seed_screen"]=good
    return results,controls,groups,detail


def emit():
    accum=[[],[],[],[]]
    for fn in sorted(report.DATA.glob("v2workspace*/turnabout_*.json")):
        name=fn.stem[len("turnabout_"):]
        assert name[:-1] in STEMS and name[-1] in "123"
        ref=fn.relative_to(report.DATA)
        info=report.read(ref)
        assert info["run"]==name
        for dest,rows in zip(accum,evaluate(info,report.read(ref.with_name(name+".json"))),strict=True):
            dest.extend(rows)
    for name,rows in zip(("answers","copies","pairs","scores"),accum,strict=True):
        if rows:
            assert len({r["run"] for r in rows})==len(accum[-1])//2
            report.output("turnabout_"+name+".csv",rows)
    print("TURNABOUT",len(accum[-1])//2,"fits",len(accum[0]),"free replies")


if __name__=="__main__":
    emit()
