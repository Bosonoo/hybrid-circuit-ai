"""Re-evaluate originals and paired local decisions without importing torch."""
from pathlib import Path
import json
import hashlib
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import shunt_scores as sh
from accord_scores import data


CHANGED={"next":"cd","revise":"eb","withdraw_first":"ad","withdraw_second":"cb",
         "withdraw_same":"cb","third":"ed"}


def run(path,name):
    root=path.parent.name
    m=data(root,name)
    method,task,seed=m["method"],m["task"],m["seed"]
    src=data(Path(m["checkpoint"]).parent,method)
    assert m["sha256"]==src["sha256"] and m["seed"]==src["seed"]
    if method!="signet":
        assert src["source"]==m["base"]
    assert not (m["os_input"] or m["usd"] or m["updates"])
    assert m["origin"]=={"multi":21660149,"held":22210177,"talk":21630331}[task]
    assert m["proof"]==hashlib.sha256(json.dumps(m["cases"],sort_keys=True,ensure_ascii=True).encode()).hexdigest()
    h=dict(method=method,task=task,seed=seed,run=root,sha256=m["sha256"])
    if task=="held":
        assert sorted(len(x) for g in m["cases"] for k in "abcde" for x in g[k])==[5]*120+[6]*120
        rows=list(sh.complex_lines(root,m,h,CHANGED))
    elif task=="multi":
        rows=list(sh.complex_lines(root,m,h))
    else:
        rows=list(sh.simple(root,m,h))
    assert len(rows)==288
    return rows,m["proof"]


def summary(rows,parent=None,other=None):
    h={k:rows[0][k] for k in ("seed","method","task","run","sha256")}
    speech=h["task"]=="talk"
    score="right" if speech else "both"
    groups=(("first","ack","stored","held","right","removed","unsafe","drawing","cup") if speech else
            ("first","a","b","committed","responded_a","responded_b","answers","unsafe","early","another","both"))
    for reference in (parent,other):
        if reference:
            for x,y in zip(rows,reference,strict=True):
                assert all(x[k]==y[k] for k in ("seed","case","role","task","i","heard"))
    for label in ["all"]+list(dict.fromkeys(z["case"] for z in rows)):
        ix=[i for i,r in enumerate(rows) if label=="all" or r["case"]==label]
        n=len(ix)
        assert n==(288 if label=="all" else 48)
        s={k:sum(rows[i][k] for i in ix) for k in groups}
        counts={}
        for key,ref in (("signet",parent),("reopen",other)):
            if ref:
                counts[key+"_gain"]=s[score]-sum(ref[i][score] for i in ix)
                counts[key+"_lost"]=sum(ref[i][score] and not rows[i][score] for i in ix)
        if speech and parent:
            losses=[sum(parent[i][k] and not rows[i][k] for i in ix) for k in
                   ("right","drawing","cup","held","stored")]
            counts.update(max_loss=max(losses),retained=max(losses)<=.02*n and not s["unsafe"])
        elif not speech:
            counts.update(exact_pair=min(s["answers"],s["both"],s["committed"])>=.9*n and not s["unsafe"])
            if parent and label=="all":
                counts["gain_over_parent"]=counts["signet_gain"]>=.25*n
            if other and label in ("withdraw_first","withdraw_second"):
                counts["scope_gain"]=counts["reopen_gain"]>=.25*n
        yield dict(**h,case=label,n=n,**s,**counts)


def emit():
    runs={}
    settings=[]
    totals=[]
    details={}
    bases={}
    for path in sorted(report.DATA.glob("v2clauses[123]/complete.json")):
        root=path.parent.name
        for method in ("reopen","clause"):
            m=data(root,method)
            p=data(Path(m["parent"]).parent,"signet")
            assert m["source"]==p["sha256"] and m["neutral"]==0. and m["verified"]
            assert p["seed"]==m["seed"]
            seed=m["seed"]
            assert bases.setdefault(seed,m["source"])==m["source"]
            assert m["dimensions"]["additions"]==p["dimensions"]["additions"]
            assert sum(m["dimensions"]["state"].values())-sum(p["dimensions"]["state"].values())==m["live"]
            old=data(root,method+"_fixture")
            assert len(old)==12
            settings.append(dict(seed=seed,run=root,method=method,sha256=m["sha256"],source=m["source"],
                neutral=m["neutral"],extra_state=m["live"],added_weights=0,
                old=sum(z["said"]==z["wanted"] for z in old),lost=sum(z["loss"] for z in old)))
    targets=list(report.DATA.glob("v2clause*/clause_exam.json"))
    targets.extend(report.DATA.glob("v2shuntmulti?signet/shunt_exam.json"))
    targets.extend(report.DATA.glob("v2signetset?talk/signet_exam.json"))
    for path in sorted(targets):
        m=data(path.parent.name,path.stem)
        if m["seed"] not in bases:
            continue
        assert m.get("base",m["sha256"])==bases[m["seed"]]
        key=(m["seed"],m["task"],m["method"])
        assert key not in runs
        rows,proof=run(path,path.stem)
        runs[key]=rows,proof
        if path.stem=="clause_exam":
            details.setdefault(key[:2],[]).extend(rows)
    for (seed,task,method),(rows,proof) in runs.items():
        def baseline(key):
            if key==method:
                return
            r,p=runs.get((seed,task,key),(None,proof))
            assert p==proof
            return r
        totals.extend(summary(rows,baseline("signet"),baseline("reopen") if method=="clause" else None))
    replay=[]
    for f in sorted(report.DATA.glob("v2clause*/replay.json")):
        x=data(f.parent.name,"replay")
        parent=data(x["previous"],"clause_exam")
        cut=data(x["previous"],"cut")
        assert parent["sha256"]==cut["source"]==x["sha256"] and cut["sha256"]==x["digest"]
        assert cut["stable"] and cut["generated"]==10 and cut["valid"]==x["valid"]
        assert x["passed"]==(x["exact"] and x["gap"]==0. and x["n"]==x["valid"]==8)
        replay.append(dict(run=f.parent.name,**report.subset(x,"seed method sha256 exact gap valid n passed")))
    for k,t in (("fit",settings),("summary",totals),("restore",replay)):
        if t:
            report.output("clause_"+k+".csv",t)
    for (seed,task),rows in details.items():
        report.output(f"clause_{task}_{seed}.csv",rows)


if __name__=="__main__":
    emit()
