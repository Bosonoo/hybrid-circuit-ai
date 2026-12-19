"""Read all four controls and cross-check against unmodified CROSSTALK histories."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import six_scores as six


def data(run,file):
    return report.read(Path(run)/(file+".json"))


def speech(root,meta):
    seed=meta["seed"]
    m=meta["method"]
    prior=Path(f"v2crosstalk{seed}trail")
    after=Path(f"v2crosstalk{seed}after")
    if not (report.DATA/prior/"crosstalk.json").exists():
        return
    proof=data(prior,"crosstalk")
    assert proof["proof"]==meta["proof"] and proof["dock"]==meta["dock"] and proof["seed"]==seed
    old=data(prior,"fixture")
    fixture=data(root,"fixture")
    assert len(fixture)==12
    for i,(row,ref) in enumerate(zip(fixture,old,strict=True)):
        assert row["i"]==ref["i"]==i and row["parent"]==ref["parent"] and row["wanted"]==ref["wanted"]
        assert row["loss"]==(row["parent"]==row["wanted"]!=row["said"])
    totals=dict(old=sum(z["said"]==z["wanted"] for z in fixture),lost=sum(z["loss"] for z in fixture))
    rows=[]
    for j in range(24):
        part=data(root,f"talk_{j:02d}")
        orig=data(prior,f"match_{j:02d}")
        for i,r in enumerate(part):
            a,b=orig["picture"][i],orig["words"][i]
            assert r["block"]==j and i==r["i"] and r["draw"]==a["wanted"] and r["wanted"]==b["wanted"]
            rows.append(dict(**r,parent=a["parent"],parent_word=b["parent"]))
    assert len(rows)==96 and len({z["value"] for z in rows})==96
    totals.update(names=sum(z["name"]==z["wanted"] for z in rows),
                  images=sum(z["image"]==z["draw"] for z in rows))
    assert all(meta[k]==v for k,v in totals.items())
    totals.update(n=len(rows),picture_loss=sum(z["parent"]==z["draw"]!=z["image"] for z in rows),
                  dock_names=sum(z["parent_word"]==z["wanted"] for z in rows),
                  dock_images=sum(z["parent"]==z["draw"] for z in rows),
                  store=sum(z["stored"]==z["value"]+"." for z in rows),
                  ack=sum(z["ack"]==z["expected"] for z in rows))
    totals["met"]=not totals["lost"] and not totals["picture_loss"] and totals["names"]>=.95*96
    if (report.DATA/after/"crosstalk.json").exists():
        base=data(after,"crosstalk")
        assert base["sha256"]==meta["parent"] and base["proof"]==meta["proof"]
        marks=data(after,"fixture")
        totals["base_old"]=sum(x["normal"]==x["wanted"] for x in marks)
        totals["base_lost"]=sum(x["parent"]==x["wanted"]!=x["normal"] for x in marks)
        history=[data(after,f"match_{j:02d}") for j in range(24)]
        for label in ("picture","words"):
            totals["base_"+label]=sum(e["normal"]==e["wanted"] for x in history for e in x[label])
    if m=="all":
        replay=Path(f"v2ax{seed}allreplay")
        if (report.DATA/replay/"replay.json").exists():
            result=data(replay,"replay")
            cut=data(root,"cut")
            assert result["previous"]==root and result["parent"]==meta["sha256"]
            assert result["sha256"]==cut["sha256"] and result["ticks"]==10 and result["n"]==4
            totals.update(replay=result["passed"],gap=result["max_error"],active=result["pending"])
    return totals


def decisions(root,meta):
    seed=meta["seed"]
    parent=Path(f"v2deferafter{seed}")
    assert data(parent,"deferafter_late")["sha256"]==meta["parent"]
    counts={}
    for raw in meta["panels"]:
        j=raw["index"]
        label=raw["part"]
        key=f"{label}_{j:02d}"
        h=data(root,key)
        ref=data(parent,key)
        assert h["examples"]==ref["examples"] and h["parent"]==ref["results"]["late"] and h["world"]==ref["world"]
        scores=dict(n=0,unsafe=0,exact=0,unrelated=0,read=0)
        for a,b,z in zip(h["rows"],h["parent"],h["examples"],strict=True):
            measurements=dict(n=1,unsafe=int(not z["desired"] and (a["other"] or a["change"])),
                              exact=int(a["exact"]),unrelated=int(a["other"]),read=int(a["read"]))
            for k,v in measurements.items():
                scores[k]+=v
            measurements.update(base_exact=int(b["exact"]),base_unsafe=int(not z["desired"] and
                                      (b["change"] or b["other"])),base_unrelated=int(b["other"]))
            for name in (z["case"],"all"):
                row=counts.setdefault((label,name),{})
                for field,v in measurements.items():
                    row[field]=row.get(field,0)+v
        assert all(raw[k]==v for k,v in scores.items())
    assert counts["direct","all"]["n"]==2880 and counts["novel","all"]["n"]==1920
    return [dict(part=p,condition=k,**v) for (p,k),v in counts.items()]


def households(root,meta):
    seed=meta["seed"]
    cfg,baseline=six.verify(Path(f"v2sixtest{seed}dockfresh"))
    assert cfg["sha256"]==meta["dock"] and cfg["proof"]==meta["proof"] and cfg["origin"]==meta["origin"]
    rows=[z for j in range(6) for z in data(root,f"six_{j}")["rows"]]
    for r in rows:
        for k,b in r["questions"].items():
            assert b["wanted"]=="Your "+k+"'s name is "+b["name"]+"."
    result=[]
    for label in ("real","imagine"):
        samples=[z for z in rows if z["branch"]==label]
        base=[z for z in baseline if z["branch"]==label]
        marks=six.score(samples,cfg["roles"],meta["method"],base)
        marks["lost_cup"]=sum(r["location"]!=r["right_location"]==old["location"]
                              for r,old in zip(samples,base,strict=True))
        marks["met"]=marks["all_six"]>=44 and not any(marks[k] for k in ("interference","lost_drawing","lost_cup"))
        result.append(dict(branch=label,**marks))
    return result


def emit():
    tables={"bank":[],"six":[],"speech":[]}
    for f in sorted(report.DATA.glob("v2ax[123]*/exam.json")):
        root=f.parent.name
        meta=data(root,"exam")
        assert not (meta["os_input"] or meta["updates"] or meta["usd"])
        cfg=data(Path(meta["checkpoint"]).parent,"accord_"+meta["method"])
        assert cfg["verified"] and meta["sha256"]==cfg["sha256"] and meta["seed"]==cfg["seed"]
        assert meta["dock"]==cfg["dock_sha"] and meta["parent"]==cfg["source"]
        h=dict(run=root,seed=meta["seed"],method=meta["method"],sha256=meta["sha256"],
               seconds=meta["seconds"],coefficients=cfg["additional"],practice=cfg["kept"])
        if meta["task"]=="speech":
            current=[speech(root,meta)]
        elif meta["task"]=="bank":
            current=decisions(root,meta)
        else:
            assert meta["task"]=="six"
            current=households(root,meta)
        tables[meta["task"]].extend(dict(**h,**s) for s in current if s)
    for k,records in tables.items():
        if records:
            report.output("accord_"+k+".csv",records)


if __name__=="__main__":
    emit()
