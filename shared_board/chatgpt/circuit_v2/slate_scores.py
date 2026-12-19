"""Frozen visible-page comparison. Score complete evidence only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from fold_scores import pull
from scope_scores import instrument


ARMS=("silt","reed","slate","dispatchlink")


def compare(x,y):
    a,b=x["fields"],y["fields"]
    first,second=x["cfg"],y["cfg"]
    assert first["kind"]=="slate" and second["kind"] in ("silt","reed","scrapbook")
    for key in ("seed","origin","data","parts","size","precision","optimizer","clip",
                "peak","warm","interval","length","batch","brief","answers","shares",
                "target","stop","dispatch","pad","bookmark","scrap"):
        assert first[key]==second[key],key
    assert first["slate"] and first["dispatch"] and x["initial"]==y["initial"]
    if second["kind"]!="scrapbook":
        assert second["slate"] and first["count"]==second["count"]
    matched=all(z["all_steps"] and z["fields"]["all_tests"] for z in (x,y))
    added=[len(q-p) for q,p in zip(x["risk"],y["risk"],strict=True)]
    p,r=x["tests"],y["tests"]
    keep=[a[k]-b[k] for k in ("ordinary","fresh","scope")]
    visits=a["changed"]-b["changed"]
    copies=p["copy_pair"]-r["copy_pair"]
    improvement=max(visits,copies)>=4 and min(visits,copies)>=-1
    held=all(v>=-.02*t for v,t in zip(keep,(640,320,384),strict=True))
    passed=bool(matched and held and improvement and not any(added) and p["passed"] and a["actions"])
    return dict(run=a["run"],control=b["run"],seed=first["seed"],matched=matched,
                steps=a["steps"],other_steps=b["steps"],changed=a["changed"],copies=p["copy_pair"],
                gain_changed=visits,gain_copies=copies,gain640=keep[0],gain320=keep[1],gain384=keep[2],
                new640=added[0],new320=added[1],new384=added[2],retained=held,improved=improvement,
                courier=p["passed"],document=a["actions"],passed=passed)


def emit(index,codec):
    from document_scores import companion
    from courier_scores import emit as courier
    if not any(k.startswith(ARMS[:3]) for k in index):
        return
    trials={t["run"]:t for t in courier()}
    rows=[]
    details=[]
    for i in (1,2,3):
        group={}
        for k in ARMS:
            name=k+"base"+str(i)
            if not (index.get(name) and name in trials):
                continue
            v=companion(index[name],k,"base",i,codec)
            if not v:
                continue
            v["risk"]=(*pull(name,codec)[3:5],instrument(name,codec)[1])
            v["tests"]=trials[name]
            group[k]=v
            details.append(v["fields"])
        if "slate" in group:
            for control in ("silt","reed","dispatchlink"):
                if control in group:
                    rows.append(compare(group["slate"],group[control]))
    if details:
        report.output("books_slate.csv",details)
    if rows:
        for r in rows:
            pair=[x for x in rows if x["control"][:-1]==r["control"][:-1]]
            r["decision"]=("pending" if len(pair)<3 else
                           "passed" if all(a["passed"] for a in pair) else "failed")
        report.output("books_slate_decisions.csv",rows)
