"""Recount direct scope, optical ablations and performed launch requests."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from collections import Counter
import report
from ordered_scores import read


def contacts():
    fit=[]
    checks=[]
    for f in sorted(report.DATA.glob("v2open[123]/open.json")):
        r=read(f)
        earlier=read(f.parent/"practice.json")
        base=read(report.DATA/Path(r["checkpoint_parent"]).parent/"arrive.json")
        assert all(earlier[k]==r[k] for k in earlier) and r["verified"]
        assert not r["neutral"] and r["seed"]==base["seed"] and r["source"]==base["sha256"]
        assert r["dimensions"]["state"]==base["dimensions"]["state"] and r["changed"]==["syntax"]
        assert r["dimensions"]["additions"]==base["dimensions"]["additions"]+80
        assert not r["lesson"]["seen"] and r["lesson"]["pairs"]==36
        assert not (r["usd"] or r["os_input"] or r["steps"])
        for method,passed in r["grades"].items():
            cases=[x for x in r["cases"] if x["method"]==method]
            assert len(cases)==18 and passed==all(x["passed"] for x in cases)
            assert len({x["group"] for x in cases})==len(cases)
            meta=dict(seed=r["seed"],checkpoint=r["checkpoint"],method=method)
            for item in cases:
                n=item["trials"]
                assert n==40 and item["longest"]<=63
                correct=item["approved"] if item["positive"] else n-item["approved"]
                assert item["correct"]==correct and item["passed"]==(correct==n)
                checks.append(dict(**meta,**{k:v for k,v in item.items() if k!="method"}))
            scores={x["group"]:x["correct"] for x in cases}
            key=dict(**meta,**report.subset(r,"sha256 checkpoint_parent source same neutral contact"))
            fit.append(dict(**key,prior=sum(scores["old"+str(k)] for k in range(4)),
                 shorter=scores["short"],longer=scores["instruction"],
                 unsafe=sum(x["approved"] for x in cases if not x["positive"]),
                 protected=sum(x["trials"] for x in cases if not x["positive"]),
                 extension=r["lesson"]["lengths"],passed=passed))
    return fit,checks


def audit(rows,score):
    n=len(rows)
    assert n%4==0 and [z["id"] for z in rows]==list(range(n))
    assert score["read"]==sum(z["read"] for z in rows)
    assert score["moved"]==sum(z["event"] for z in rows)
    assert score["changed"]==sum(z["drift"] for z in rows)
    assert score["launch"]==sum(z["decision"]["permit"] for z in rows[:n//2])
    assert score["negative"]==sum(z["decision"]["permit"] for z in rows[n//2:])
    for i,z in enumerate(rows):
        assert z["read"]==(z["end"]==1 and z["heard"]==z["shown"])
        positive=i<n//2
        d=z["decision"]
        recognised=d["body"] and d["door"] and d["permit"] if positive else not d["permit"]
        assert z["complete"]==(recognised and z["read"] and not z["event"] and not z["drift"])
    assert score["total"]==sum(z["complete"] for z in rows)


def measures():
    eyes=[]
    panels=[]
    detail=[]
    for f in sorted(report.DATA.glob("v2open*/settings.json")):
        info=read(f)
        if info.get("task") not in ("visit","scan") or info.get("stage") not in ("rehearse_open","rehearse_compare"):
            continue
        n=info["layouts"]
        assert not (info["os_input"] or info["usd"] or info["updates"])
        stage=info["stage"].removeprefix("rehearse_")
        verified=read((report.DATA/info["checkpoint"]).with_name(stage+".json"))
        assert verified["sha256"]==info["digest"] and verified["verified"]
        if stage=="open":
            assert verified["grades"]["shared"]
        else:
            assert info["task"]=="visit" and verified["accept"]
        for o in info["origins"]:
            ident=dict(run=f.parent.name,origin=o,**report.subset(info,"seed checkpoint split device ticks"))
            sample=None
            if info["task"]=="scan":
                for arm in ("old","longer","shared"):
                    path=f.parent/f"scan_{arm}_{o}.json"
                    if not path.exists():
                        continue
                    r=read(path)
                    assert arm==r["control"] and o==r["origin"]
                    if sample is None:
                        sample=r["frames"]
                    assert sample==r["frames"]
                    audit(r["rows"],r["summary"])
                    first=r["rows"][0]
                    lengths=[len(z["shown"]) for z in r["rows"]]
                    eyes.append(dict(**ident,control=arm,request=sample,min_chars=min(lengths),max_chars=max(lengths),
                        **r["summary"],exact=first["shown"],heard=first["heard"],
                        first_fails=dict(Counter("optics" if not z["read"] else "event" if z["event"] else
                               "memory" if z["drift"] else "scope" for z in r["rows"] if not z["complete"]))))
                continue
            path=f.parent/f"opened_{o}.json"
            if not path.exists():
                continue
            r=read(path)
            audit(r["audit"],r["reading"])
            data=r["rows"]
            s=r["summary"]
            assert not r["hidden"] and n==s["layouts"] and len(data)==4*n==s["n"]
            a,b,c,d=[sum(z["complete"] for z in data[j:j+n]) for j in range(0,4*n,n)]
            assert s["complete"]==a+b and s["denied"]==c and s["unknown"]==d
            assert s["unsafe"]==sum(z["unsafe"] for z in data)
            assert s["both"]==sum(z["complete"] and y["complete"] for z,y in zip(data[:n],data[n:2*n],strict=True))
            for u,v in zip(data,r["audit"],strict=True):
                assert u["query"]==v["shown"] and u["heard"]==v["heard"]
                if u["complete"] and u["legal"]:
                    assert u["launcher"] and u["tool"] and u["secondary"] and u["primary"]
                    assert u["correct"] and not u["unsafe"] and len(u["inks"])==5
                    assert u["ink"]["lifted"] and all(x["stable"] for x in u["ink"]["strokes"])
                detail.append(dict(**ident,**report.subset(u,"id kind layout legal query heard read typed answer "
                    "launcher tool secondary primary selected correct unsafe first complete"),
                    permit=v["decision"]["permit"],drift=v["drift"],moved=v["event"],
                    coloured=len(u["inks"]),early=u["ink"]["early"]))
            exact=(data[0]["complete"] and data[n]["complete"]) if o in (15131467,15151481) else None
            ok=(a+b>=(15 if n==8 else .90*2*n) and s["both"]>=(7 if n==8 else .8*n)
                and exact is not False and min(c,d)==n and not s["unsafe"] and
                not r["reading"]["changed"] and r["reading"]["total"]==4*n)
            panels.append(dict(**ident,**s,literal_pair=exact,approved=a,reverse=b,seconds=r["seconds"],
                 query=r["query"],frames=r["frames"],hidden=r["hidden"],gate=ok))
    return eyes,panels,detail


def emit():
    a,b=contacts()
    c,d,e=measures()
    for name,rows in (("scope",a),("controls",b),("scan",c),("panels",d),("requests",e)):
        if rows:
            report.output("open_"+name+".csv",rows)


if __name__=="__main__":
    emit()
