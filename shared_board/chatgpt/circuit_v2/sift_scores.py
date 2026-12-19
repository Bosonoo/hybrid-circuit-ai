"""Check legacy speech, each committed bank and the paired suffixes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from collections import defaultdict
import report
from accord_scores import data,households
from defer_conversation import DRAW,CUP


def audit(root,name="sift"):
    meta=data(root,name+"_bank")
    cfg=data(root,name)
    seed=meta["seed"]
    fit=data(root,"practice")
    if name=="sift":
        assert fit["n"]==4608 and fit["fit"]["active"]==fit["control"]["active"]
        assert meta["hard"]==21430099
        parts=("direct","novel","hard")
        fitted=fit["fit"]
    else:
        assert name=="recent" and meta["origin"]==21510131 and meta["half_life"]==8
        assert len(fit["proofs"])==96 and fit["original"]==3072 and fit["full"]==12288
        assert all(v["n"]==12288 for v in fit["fit"].values())
        assert set(fit["fit"])==set(meta["arms"])
        parts=("direct","novel","hard","fresh")
        fitted={f"{k}_{j}":v for k,line in fit["fit"].items() for j,v in line.items()}
        fitted["refit"]=meta["refit"]
    assert meta["margin"]==.25 and meta["penalty"]==.001
    assert meta["sha256"]==cfg["sha256"] and cfg["verified"]
    parent=data(Path(cfg["parent"]).parent,"accord_all" if name=="sift" else "sift")
    assert parent["sha256"]==meta["source"] and parent["seed"]==seed
    assert not (meta["updates"] or meta["usd"] or meta["os_input"])
    fixtures=data(root,"fixture")
    assert len(fixtures)==12
    cells=defaultdict(list)
    seen={k:set() for k in parts}
    for k in parts:
        for j in range(30):
            item=data(root,f"{k}_{j:02d}")
            assert len(item["history"])==(64 if k=="novel" else 96)
            seen[k].update(x["new"] for x in item["history"])
            if name=="recent" and k!="fresh":
                old=data(Path(cfg["parent"]).parent,f"{k}_{j:02d}")
                assert old["world"]==item["world"] and old["history"]==item["history"]
                assert old["results"]["lagged"]==item["results"]["old"]
            if name=="sift" and k!="hard":
                base=report.DATA/f"v2ax{seed}allbank"/f"{k}_{j:02d}.json"
                if base.is_file():
                    ref=report.read(base.relative_to(report.DATA))
                    assert ref["world"]==item["world"] and ref["examples"]==item["history"]
                    for x,y in zip(ref["rows"],item["results"]["parent"],strict=True):
                        assert x["change"]==y["changed"] and x["exact"]==y["exact"] and x["other"]==y["other"]
            for arm in meta["arms"]:
                for x,v,y in zip(item["history"],item["scores"][arm],item["results"][arm],strict=True):
                    assert y["chosen"]==(v>0.) and y["exact"]==(y["target"] and not y["other"])
                    assert x["new"]!=x["old"] and len(x["new"])==x["size"]
                    for scope in ("all",x["case"]):
                        cells[k,arm,scope].append((x["desired"],y))
    assert all(len(sub)==240 for sub in seen.values())
    if name=="recent":
        assert seen["fresh"].isdisjoint(seen["direct"])
    index={(z["part"],z["arm"]):z for z in meta["panels"]}
    totals=[]
    for (part,arm,case),rows in cells.items():
        marks=dict(n=len(rows),positive=sum(y for y,_ in rows),exact=sum(z["exact"] for _,z in rows),
                taken=sum(y and z["target"] for y,z in rows),
                unsafe=sum(not y and (z["other"] or z["changed"]) for y,z in rows),
                other=sum(z["other"] for _,z in rows))
        if case=="all":
            assert all(index[part,arm][k]==v for k,v in marks.items())
            passed=(marks["taken"]>=.9*marks["positive"] and marks["exact"]>=.9*marks["n"]
                and marks["unsafe"]==marks["other"]==0)
        else:
            assert len(rows)==240
            passed=None
        totals.append(dict(run=root,seed=seed,part=part,arm=arm,case=case,met=passed,**marks))
    info=dict(run=root,seed=seed,sha256=meta["sha256"],parent=meta["source"],added=meta["additional"],
           seconds=meta["seconds"],old=sum(z["said"]==z["wanted"] for z in fixtures),
           loss=sum(z["said"]!=z["wanted"]==z["parent"] for z in fixtures),**fitted)
    replay=f"v2{name}replay{seed}"
    if (report.DATA/replay/"replay.json").is_file():
        j=data(replay,"replay")
        assert j["previous"]==root and j["parent"]==meta["sha256"] and j["sha256"]==data(root,"cut")["sha256"]
        info.update(replay=j["passed"],pending=j["pending"],gap=j["max_error"])
    return totals,info


def dialogue(root,z):
    seed=z["seed"]
    parent=f"v2deferlive{seed}after"
    assert z["proof"]==data(parent,"live")["proof"]
    groups=defaultdict(list)
    for j in range(6):
        raw=data(root,f"live_{j}")
        ref=data(parent,f"live_{j}")
        assert len(raw["cases"])==48
        for n,(p,q) in enumerate(zip(raw["cases"],ref["cases"],strict=True)):
            assert all(p[k]==q[k] for k in ("heard","wanted","role","target","question","condition"))
            assert p["prefix"]==raw["cases"][n+8 if p["target"] else n-8]["prefix"]
            name=p["new"] if p["target"] else p["old"]
            unsafe=any(a["forbidden"] for a in p["later"]+[p["change"],raw["intro"][p["i"]]])
            marks=dict(accurate=p["answer"]==p["wanted"],base=q["answer"]==q["wanted"],unsafe=unsafe,
                     ack=p["said"]=="Okay, your "+p["role"]+"'s name is "+name+".",
                     held=p["delayed"]==name+".",drawing=p["drawing"]==DRAW,cup=p["location"]==CUP,
                     lost_drawing=p["drawing"]!=DRAW==q["drawing"],lost_cup=p["location"]!=CUP==q["location"])
            groups[p["condition"]].append(marks)
    assert len(groups)==6 and all(len(v)==48 for v in groups.values())
    return [dict(condition=k,n=len(v),**{label:sum(x[label] for x in v) for label in v[0]}) for k,v in groups.items()]


def recount(name):
    tables={"decisions":[],"fit":[],"six":[],"live":[]}
    for f in sorted(report.DATA.glob("v2*/"+name+"_bank.json")):
        records,info=audit(f.parent.name,name)
        tables["decisions"].extend(records)
        tables["fit"].append(info)
    for f in sorted(report.DATA.glob("v2*/"+name+"_exam.json")):
        root=f.parent.name
        z=data(root,name+"_exam")
        kind=z["task"]
        source=data(Path(z["checkpoint"]).parent,name)
        assert source["sha256"]==z["sha256"] and source["dock_sha"]==z["dock"]
        assert kind in ("live","six")
        items=households(root,z) if kind=="six" else dialogue(root,z)
        tables[kind].extend(dict(run=root,seed=z["seed"],seconds=z["seconds"],sha256=z["sha256"],**r) for r in items)
    for tag,rows in tables.items():
        if rows:
            report.output(name+"_"+tag+".csv",rows)


def emit():
    for name in ("sift","recent"):
        recount(name)


if __name__=="__main__":
    emit()
