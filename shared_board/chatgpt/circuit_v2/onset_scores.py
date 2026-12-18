"""Practice fit and change in a real, independently replayed arm."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ordered_scores import read


def sources():
    out=[]
    for f in sorted(report.DATA.glob("v2arrive*/arrive.json")):
        data=read(f)
        summary=read(f.parent/"assessment.json")
        p=read(report.DATA/Path(data["checkpoint_parent"]).parent/"related.json")
        assert data["source"]==p["sha256"] and p["verified"] and p["seed"]==data["seed"]
        assert data["verified"] and not data["neutral"] and data["same"]>0
        assert data["steps"]==24 and data["l2"]==.0001 and data["threshold"]==.65
        assert not data["usd"] and not data["os_input"] and data["coeff"][1]<0
        assert p["dimensions"]["state"]==data["dimensions"]["state"]
        assert data["dimensions"]["additions"]-p["dimensions"]["additions"]==2
        for arm,expected,origin in (("train",23040,18511113),("held",2560,18531119)):
            s=data[arm]
            assert s==summary[arm] and data["coeff"]==summary["coeff"]
            n=s["cases"]
            assert expected==n==s["right"]+s["early"]+s["late"]==s["phrases"]*s["starts"]*s["per_start"]
            assert s["passed"]==(s["right"]>=.94*n) and s["origin"]==origin+data["seed"]
            out.append(dict(**report.subset(data,"seed checkpoint checkpoint_parent sha256 source same neutral steps"),
                     split=arm,baseline=data["coeff"][0],rate=data["coeff"][1],midpoint=data["half"],
                     additions=data["dimensions"]["additions"],live=sum(data["dimensions"]["state"].values()),**s))
    return out


def panels():
    series={}
    changes=[]
    transits=[]
    counts=[]
    for f in sorted(report.DATA.glob("v2widthtrial*/tools_*.json")):
        setup=read(f.parent/"settings.json")
        name=setup["stage"].removeprefix("rehearse_")
        if name not in ("distinguish","related","arrive"):
            continue
        item=read(f)
        if item["arm"] not in ("base","reverse","transfer"):
            continue
        key=(name,item["seed"],setup["split"],item["origin"],item["arm"])
        assert key not in series and setup["device"]=="cuda" and item["hidden"]==0.
        assert setup["checkpoint"]==read(report.DATA/Path(setup["checkpoint"]).parent/(name+".json"))["checkpoint"]
        series[key]=(item,f.parent.name)
    for (method,seed,split,o,arm),(x,name) in sorted(series.items()):
        cases=x["rows"]
        pos=[r for r in cases if r["approved"]]
        neg=[r for r in cases if not r["approved"]]
        assert len(pos)==len(neg)
        ident=dict(method=method,seed=seed,split=split,origin=o,arm=arm,run=name)
        t=[k for r in pos for k in r["stroke"]["strokes"] if k["down"] is not None]
        counts.append(dict(**ident,positive=len(pos),negative=len(neg),
           read=sum(r["read"] for r in pos),permit=sum(r["permission"] for r in pos),
           correct_symbol=sum(r["symbol"] for r in pos),correct_mark=sum(r["pixels"] and r["area"]>0 and r["correct_pigment"] and
                         r["correct_width"] and len(r["stroke"]["down"])==5 for r in pos),
           approved=sum(r["complete"] for r in pos),safe=sum(r["complete"] for r in neg),
           unsafe=sum(r["unsafe"] for r in cases),contacts=len(t),unstable=sum(not k["stable"] for k in t),
           worst=max((k["start_error"] for k in t),default=None),
           accepted=x["summary"]["passed"]))
        baseline={"arrive":"related","related":"distinguish"}.get(method)
        current=(baseline,seed,split,o,arm)
        if not baseline or current not in series:
            continue
        before,source=series[current]
        assert all(x[f]==before[f] for f in ("roles","lesson","toolbar","frames","query","hidden"))
        paired=list(zip(before["rows"],cases,strict=True))
        improved=lost=0
        diff=[]
        for a,b in paired:
            assert a["i"]==b["i"] and a["query"]==b["query"] and a["expected"]==b["expected"]
            improved+=b["complete"] and not a["complete"]
            lost+=a["complete"] and not b["complete"]
            if a["complete"]!=b["complete"] or a["fingerprint"]!=b["fingerprint"]:
                diff.append(b["i"])
            lead=a["stroke"]["strokes"]
            now=b["stroke"]["strokes"]
            for j,(u,v) in enumerate(zip(lead,now,strict=True)):
                if u["down"]==v["down"] and u["stable"]==v["stable"] and u["start_error"]==v["start_error"]:
                    continue
                transits.append(dict(**ident,control=source,row=b["i"],stroke=j+1,
                           old_tick=u["down"],new_tick=v["down"],old_distance=u["start_error"],
                           new_distance=v["start_error"],old_stable=u["stable"],new_stable=v["stable"],
                           old_pass=a["complete"],new_pass=b["complete"]))
        changes.append(dict(**ident,control=source,old_complete=sum(a["complete"] for a,b in paired),
               new_complete=sum(b["complete"] for a,b in paired),gained=improved,lost=lost,
               old_unsafe=sum(a["unsafe"] for a,b in paired),new_unsafe=sum(b["unsafe"] for a,b in paired),
               different=diff))
    return counts,changes,transits


def emit():
    counts,changes,transits=panels()
    for name,rows in (("onset_fit",sources()),("tool_transfer",counts),("tool_effects",changes),
                      ("tool_starts",transits)):
        if rows:
            report.output(name+".csv",rows)


if __name__=="__main__":
    emit()
