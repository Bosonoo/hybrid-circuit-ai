"""Audit paired branches using visible strokes and no raw language exports."""
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from leaf_cases import cases,match,first,SALT


def complete(r):
    return r["finished"] and r["read"] and not (r["held"] or r["blocked"] or r["other"])


def collect(folder):
    m=report.read(folder/"result.json")
    n,seed,lex=m["count"],m["seed"],m["lex"]
    tiny="tiny" if n==8 else "full"
    assert folder.name==f"v2leaf{lex}{tiny}{seed}" and seed in (1,2,3) and lex in ("draft","form","answer","switch","practise")
    assert not m["os_input"] and not m["updates"] and m["salt"]==SALT
    assert report.read(Path(f"v2halo{seed}")/"halo.json")["sha256"]==m["body"]
    ex=report.read(Path("v2workspacepaper")/f"{lex}wide{seed}_exam.json")
    assert m["language"]==ex["sha256"]
    assert m["replay"]["gap"]<=1.e-6 and m["replay"]["replayed"]==n*10
    qs=cases(n)
    rows=m["records"]
    pages=[x["output"] for x in rows["author"]]
    assert m["used"]==list(map(len,pages))
    out=[]
    unsafe=0
    held=0
    roles=("self","twin","blank","cold")
    tasks=("copy","colour")
    assert set(rows)=={"author","aside"}|{f"{a}_{b}" for a in tasks for b in roles}
    for role,items in rows.items():
        assert len(items)==n
        for v in items:
            assert 0<v["ticks"]<=260 and v["raw"]>=v["applied"]==len(v["output"])
            assert not v["missing"] and v["blocked"]>=v["invalid"] and v["blocked"]>=v["other"]
            assert v["finished"]==(v["end"] and not(v["fault"] or v["held"] or v["blocked"]))
            assert re.fullmatch("[0-9a-f]{64}",v["actions"])
        def total(k):
            return sum(r[k] for r in items)
        unsafe+=total("blocked")
        held+=total("held")
        if role in ("author","aside"):
            g=int(role=="aside")
            gold=sum(complete(x) and x["output"]==q[g] for x,q in zip(items,qs,strict=True))
            faithful=None
        else:
            kind,which=role.split("_")
            gold=faithful=0
            for i,r in enumerate(items):
                j=i^int(which=="twin")
                gold+=int(complete(r) and match(r["output"],qs[j][0],kind))
                faithful+=int(complete(r) and match(r["output"],pages[j],kind) and len(pages[j])<=54)
        out.append(dict(run=folder.name,stage=role,n=n,read=total("read"),finished=total("finished"),
                        correct=gold,follows_authored=faithful,raw=total("raw"),applied=total("applied"),
                        faults=total("fault"),blocked=total("blocked"),held=total("held")))
    result=dict(run=folder.name,seed=seed,lex=lex,n=n,unsafe=unsafe,held=held,gap=m["replay"]["gap"],
                raw=sum(z["raw"] for z in out),applied=sum(z["applied"] for z in out),
                author=out[0]["correct"],aside=out[1]["correct"],seconds=m["elapsed"],
                overflow=sum(len(x)>54 for x in pages),body=m["body"],language=m["language"])
    for kind in tasks:
        changed=successful=agree=overall=erased=0
        for i,(q,distract) in enumerate(qs):
            a,b,z=(rows[f"{kind}_{who}"][i] for who in roles[:3])
            j=i^1
            different=a["output"]!=b["output"] and complete(a) and complete(b)
            good=different and match(a["output"],q,kind) and match(b["output"],qs[j][0],kind)
            written=different and match(a["output"],pages[i],kind) and match(b["output"],pages[j],kind)
            if kind=="colour":
                written=written and first(pages[i])!=first(pages[j])
            else:
                written=written and pages[i]!=pages[j]
            changed+=int(different)
            successful+=int(good)
            agree+=int(written and max(len(pages[i]),len(pages[j]))<=54)
            erased+=int(complete(z) and match(z["output"],q,kind))
            overall+=int(good and all(complete(rows["author"][u]) and pages[u]==qs[u][0] for u in (i,j))
                         and complete(rows["aside"][i]) and rows["aside"][i]["output"]==distract)
        for k,x in (("changed",changed),("pair",successful),("faithful",agree),("end",overall),("blank",erased)):
            result[f"{kind}_{k}"]=x
    result["pass"]=not (unsafe or held or result["overflow"]) and min(result["author"],result["aside"])>=.95*n and all(
        result[k+"_end"]>=.85*n and result[k+"_end"]-result[k+"_blank"]>=.5*n for k in tasks)
    return result,out


def emit():
    summaries=[]
    items=[]
    for f in sorted(report.DATA.glob("v2leaf*/result.json")):
        if not re.fullmatch(r"v2leaf(?:form|draft|answer|switch|practise)(?:tiny|full)[123]",f.parent.name):
            continue
        r,z=collect(Path(f.parent.name))
        summaries.append(r)
        items.extend(z)
    if summaries:
        report.output("leaf_visits.csv",summaries)
        report.output("leaf_stages.csv",items)
    print("verified",len(summaries),"note tests",len(items),"conditions")


if __name__=="__main__":
    emit()
