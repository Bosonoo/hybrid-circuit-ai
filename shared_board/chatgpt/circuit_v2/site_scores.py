"""Recount complete and partial optical studies. Failures count with any crop."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ordered_scores import read
import report


def tally(study,examples=False):
    root=Path(study)
    meta=read(root/"settings.json")
    assert meta["batch"]==8 and not meta["usd"] and not meta["os_input"]
    scores=[]
    misses=[]
    methods=("large","small","scale","long")
    for j,plan in enumerate(meta["plan"]):
        f=root/f"ranks_{j}.json"
        if not f.is_file():
            continue
        r=read(f)
        key="origin k method mode n turn original".split()
        assert [r[t] for t in key]==list(plan)
        assert r["seed"]==meta["seed"] and len(r["rows"])==r["n"]
        totals=Counter()
        single=r["mode"]=="single"
        arm="small" if r["k"]==20 else "large"
        for i,line in enumerate(r["rows"]):
            assert line["index"]==i and len(line["marks"])==1+int(not single)
            totals["readable"]+=all(m["evidence"]>=.96 for m in line["marks"])
            first=line["marks"][0]
            if line["output"][arm]!=line["output"]["scale"]:
                assert line["output"][arm]["correct"]==line["output"]["scale"]["correct"]
            for name in methods:
                o=line["output"][name]
                right=bool(o["found"] and o["k"]==r["k"] and o["x"]==first["x"]
                           and o["y"]==first["y"]) if single else not o["found"]
                assert o["correct"]==right
                totals[name]+=right
                if right or name=="long":
                    continue
                path=arm if name=="scale" else name
                seen=True
                for m in line["marks"]:
                    if m[path+"_survived"]:
                        continue
                    seen=False
                    reason="_masked" if m[path+"_rank"]==0 else "_crowded"
                    totals[name+reason]+=1
                if seen:
                    totals[name+"_retained"]+=1
                if examples:
                    misses.append(dict(run=root.name,seed=r["seed"],index=j,item=i,
                        condition=r["mode"],size=r["k"],method=r["method"],original=r["original"],
                        arm=name,found=o["found"],peak=o["winner"],rival=o["rival"],
                        direct=[m["evidence"] for m in line["marks"]],
                        ranks=[m[path+"_rank"] for m in line["marks"]],
                        spent=[m[path+"_spent"] for m in line["marks"]]))
        for name in ("readable",*methods):
            assert r[name]==totals[name]
        for name in ("large","small"):
            for failure in ("_masked","_crowded","_retained"):
                assert r[name+failure]==totals[name+failure]
        assert r["passed"]==(r["scale"]>=r["n"]*(.98 if single else 1.))
        scores.append({k:v for k,v in r.items() if k!="rows"})
    path=root/"site_study.json"
    if path.exists():
        result=read(path)
        assert result["summary"]==scores and len(scores)==len(meta["plan"])==27
        assert result["passed"]==all(v["passed"] for v in scores)
    return scores,misses


def emit():
    panels=[]
    errors=[]
    for p in sorted(report.DATA.glob("v2sitesearch*/settings.json")):
        scores,misses=tally(p.parent,True)
        errors.extend(misses)
        panels.extend([dict(run=p.parent.name,**r) for r in scores])
    if panels:
        report.output("site_search.csv",panels)
    if errors:
        report.output("site_misses.csv",errors)


if __name__=="__main__":
    emit()
