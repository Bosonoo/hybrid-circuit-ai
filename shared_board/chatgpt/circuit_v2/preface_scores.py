"""Every assisted comparison is separate. Count unaided symptoms and interventions."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import accord_scores as a
import report


def settings(q,name):
    info=a.data(q,name)
    if name=="prefacer":
        first=a.data(Path(info["donor"]).parent,"preface")
        assert first["sha256"]==info["donor_sha"] and first["source"]==info["source"] and info["copied"]
    assert info["verified"] and not info["os_input"] and info["usd"]==0.
    parent=a.data(Path(info["parent"]).parent,"accord_all")
    assert parent["sha256"]==info["source"] and parent["teacher"]==info["labels"]
    assert (info["live"],info["additional"])==(6,8228)
    f=info["fit"]
    assert f["request"]["positive"]==[128]*6 and f["request"]["observations"]==6912
    assert f["start"]["positive"]==[3456] and f["start"]["observations"]==229600
    assert all(sum(v)==128 for v in f["next"])
    dims=info["dimensions"]
    old=a.data(q,"fixture")
    assert len(old)==12
    row=dict(method=name,seed=info["seed"],sha256=info["sha256"],parent=info["source"],state=sum(dims["state"].values()),
             added=info["additional"],total_extra=dims["additions"],old=sum(z["wanted"]==z["said"] for z in old),
             losses=sum(z["loss"] for z in old),training=info["seconds"])
    return info,row


def speech(root,raw,items):
    groups=raw["groups"]
    first=raw["task"]=="original"
    assert len(groups)==(24 if first else 12)
    seed=raw["seed"]
    counts=defaultdict(list)
    names=set()
    prep=0
    for j,group in enumerate(groups):
        packet=a.data(root,f"talk_{j:02d}")
        ref=a.data(f"v2ax{seed}allspeech",f"talk_{j:02d}") if first else None
        for k,(before,after) in enumerate(zip(packet["earlier"],packet["setup"],strict=True)):
            assert before["expected"]==after["expected"]
            for stage in ("greet","ack","image"):
                prep+=int(bool(after[stage]["steps"]))
        for case in packet["cases"]:
            i=case["slot"]
            name=case["value"]
            label=case["label"]
            names.add(name)
            assert group["values"][i]==name and group["role"]==case["role"]
            if ref is not None:
                expected=ref[i]["name" if label=="practice" else "image"]
                assert case["parent"]["answer"]==expected
            wants=case["wanted"]
            if label in ("practice","past","tell"):
                assert wants=="Your "+case["role"]+"'s name is "+name+"."
            control=case["parent"]["answer"]
            for model in ("parent","current","ungrounded"):
                choice=case[model]
                steps=choice["steps"]
                assert bool(steps)==bool(choice["peak"]>0.)
                predicted=choice["answer"]
                r=dict(block=j,i=i,value=name,role=case["role"],question=case["prompt"],expected=wants,said=predicted,
                    opened=bool(steps),events=len(steps),start=steps==[0],stray=any(k!=0 for k in steps),
                    peak=choice["peak"],exact=predicted==wants,lost=control==wants!=predicted,
                    changed=control!=predicted,repaired=control!=wants==predicted,
                    false_name=predicted!="I don't know." and predicted!=control and label in
                                 ("empty","different","erased","unrelated"))
                counts[label,model].append(r)
                if model=="current" and (not r["exact"] or r["stray"]):
                    items.append(dict(run=root,seed=seed,part=raw["task"],label=label,**r))
    assert len(names)==96
    summary=[]
    for (label,model),rows in counts.items():
        assert len(rows)==96
        stats={k:sum(r[k] for r in rows) for k in ("opened","events","start","stray","exact","lost",
                                                 "changed","repaired","false_name")}
        check=raw["totals"][label]
        assert check[0]==96
        if model=="current":
            assert (stats["exact"],stats["opened"])==tuple(check[2:])
        elif model=="parent":
            assert stats["exact"]==check[1]
        if label in ("practice","past","tell"):
            passed=stats["exact"]>=(.95 if label=="practice" else .90)*96
        else:
            passed=not (stats["opened"] or stats["false_name"] or stats["lost"])
        summary.append(dict(seed=seed,run=root,part=raw["task"],label=label,model=model,n=len(rows),
                            **stats,prior_contact=prep if model=="current" else None,
                            met=passed and (model!="current" or (not prep and (raw["method"]!="prefacer" or not stats["stray"])))))
    return summary


def emit():
    tables={"fit":[],"answer":[],"six":[],"misses":[]}
    for f in sorted(report.DATA.glob("v2preface*[123]/complete.json")):
        name=f.parent.name[2:-1]
        if name not in ("preface","prefacer"):
            continue
        info,rec=settings(f.parent.name,name)
        seed=info["seed"]
        ref=f"v2{name}replay{seed}"
        if (report.DATA/ref/"replay.json").is_file():
            z=a.data(ref,"replay")
            cut=a.data(z["previous"],"cut")
            assert z["sha256"]==cut["sha256"] and z["source"]==info["sha256"]
            assert z["n"]==4 and z["ticks"]==10 and z["exact"] and z["gap"]==0.
            rec.update(exact=z["exact"],gap=z["gap"],waiting=z["active"],replay=z["passed"])
        tables["fit"].append(rec)
    for f in sorted(report.DATA.glob("v2preface*/preface_exam.json")):
        root=f.parent.name
        raw=a.data(root,"preface_exam")
        cfg=a.data(Path(raw["checkpoint"]).parent,raw["method"])
        assert raw["sha256"]==cfg["sha256"] and raw["seed"]==cfg["seed"] and raw["parent"]==cfg["source"]
        if raw["task"]=="six":
            for row in a.households(root,raw):
                tables["six"].append(dict(seed=raw["seed"],run=root,sha256=raw["sha256"],**row))
        else:
            tables["answer"].extend(speech(root,raw,tables["misses"]))
    for k,rows in tables.items():
        if rows:
            report.output("preface_"+k+".csv",rows)


if __name__=="__main__":
    emit()
