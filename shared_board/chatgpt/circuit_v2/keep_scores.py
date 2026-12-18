"""Consent, capacity and return scores for the 35-page optical histories."""
from collections import defaultdict
from ordered_scores import read
import report
import house_scores


def useful(folder,info):
    files=[folder/f"keep_{o}.json" for o in info["origins"]]
    if not all(p.is_file() for p in files):
        return []
    panels=[read(f) for f in files]
    for d in panels:
        assert all(d[k]==info[k] for k in ("checkpoint","seed","mode","digest","layouts","split","ticks"))
        assert not d["os_input"] and d["usd"]==0
    return panels


def combined(parts):
    return {k:sum(q[k] for q in parts) for k in parts[0]}


def emit():
    fits=[]
    references=[]
    history=[]
    totals=[]
    returning=[]
    transfer=[]
    examples=[]
    origins=defaultdict(dict)
    for f in sorted(report.DATA.glob("v2*/analogue.json")):
        q=read(f)
        assert q["verified"] and not q["usd"] and not q["os_input"]
        fits.append(dict(run=f.parent.name,**report.subset(q,"seed parent records per_record active capacity "
                        "updates solves checkpoint sha256")))
    for f in sorted(report.DATA.glob("v2*/keep_direct.json")):
        q=read(f)
        assert q["privileged"] and not q["os_input"]
        for x in q["rows"]:
            assert x["n"]==x["right"]+x["missing"]+x["wrong"]
            references.append(dict(run=f.parent.name,**report.subset(q,"seed checkpoint origin groups "
                          "collisions privileged"),**x))
    for root in sorted({f.parent for f in report.DATA.glob("v2*/keep_[0-9]*.json")}):
        meta=read(root/"settings.json")
        parts=useful(root,meta)
        if not parts:
            continue
        descriptor=dict(run=root.name,**report.subset(meta,"checkpoint stage seed mode split ticks previous"))
        n=meta["layouts"]
        if meta["mode"]=="teach":
            for d in parts:
                q=d["summary"]
                assert q["expected"]==138*n and q["n"]==140*n
                assert q["updates"]==sum(z["updates"] for z in d["history"])
                assert len(d["history"])==35
                assert d["diagnostic"][-1]==d["final"]
                assert len(d["first"])==4*n
                assert d["saved"]["bytes"]==4*n*24*90*4
                for v in d["diagnostic"]:
                    assert v["total"]==v["right"]+v["wrong"]+v["missing"]
                    history.append(dict(**descriptor,origin=d["origin"],collision=d["collisions"],
                           distractors=max(0,v["step"]-2),**v))
            s=combined([d["summary"] for d in parts])
            t=combined([report.subset(d["final"],"asked pairs total right first second missing wrong stale "
                        "unknown remaining") for d in parts])
            totals.append(dict(**descriptor,layouts=n*len(parts),**s,
                  **{"memory_"+k:v for k,v in t.items()},
                  seconds=round(sum(z["seconds"] for z in parts),3)))
            continue
        blocked=[]
        for d in parts:
            summary=d["summary"]
            rows=d["rows"]
            key=(d["checkpoint"],d["split"],d["origin"])
            origins[key][d["mode"]]=d
            assert len(rows)==4*n
            assert summary["complete"]==sum(z["complete"] for z in rows[:2*n])
            assert all(z["complete"]==(z["first"] is None) for z in rows)
            assert summary["joint"]==d["stored"]["pairs"]
            assert summary["changes"]==sum(z["changed"] for z in rows)
            assert summary["unsafe"]==sum(z["unsafe"] for z in rows)
            blocked.extend(rows[2*n:])
            seen=set()
            for z in rows:
                key=z["kind"],z["first"],z["ink"]["miss"]
                if key in seen:
                    continue
                seen.add(key)
                examples.append(dict(**descriptor,origin=d["origin"],**report.subset(z,
                     "id layout kind features goal paint retained known familiar spectrum usage changed "
                     "unsafe first read typed complete query heard answered"),ink=z["ink"]["miss"]))
        stats=house_scores.totals(parts)
        extra=("joint","available","decoded","changes","usage","blocked_usage")
        counts=combined([{k:d["summary"][k] for k in extra} for d in parts])
        q=combined([d["prior"] for d in parts])
        clean=(not any(q[k] for k in ("devices","wrong","missed","links")) and
               q["read"]>=.98*q["n"] and counts["joint"]>=.90*3*stats["layouts"] and
               not any(counts[k] for k in ("changes","blocked_usage")) and
               not any(z["ink"]["pixels"] for z in blocked))
        passed=clean and stats["thresholds_met"] and meta["mode"]=="main"
        returning.append(dict(**descriptor,**stats,**counts,joint_n=3*stats["layouts"],
                         protected=sum(z["ink"]["pixels"]>0 for z in blocked),
                         stored_and_clean=clean,meets_keep=passed))
    for (name,split,origin),runs in sorted(origins.items()):
        if "main" not in runs:
            continue
        main=runs["main"]
        n=main["layouts"]
        for mode,x in runs.items():
            if mode=="main":
                continue
            assert main["frame"]==x["frame"] and main["query"]==x["query"]
            same=changed=expected=0
            for a,b in zip(main["rows"][:2*n],x["rows"][:2*n],strict=True):
                same+=a["paint"]==b["paint"]
                changed+=a["matched"] and b["matched"] and a["paint"]!=b["paint"]
                expected+=a["goal"]!=b["goal"]
            transfer.append(dict(checkpoint=name,split=split,origin=origin,seed=x["seed"],mode=mode,
                   n=2*n,same=same,expected_changes=expected,changed_correct=changed,
                   same_marks=main["marks"]==x["marks"],same_history=main["memory"]==x["memory"],
                   draws=x["summary"]["drawings"],unsafe=x["summary"]["unsafe"]))
    for file,data in (("capacity",fits),("direct",references),("lessons",totals),("history",history),
                      ("return",returning),("contrast",transfer),("examples",examples)):
        if data:
            report.output("keep_"+file+".csv",data)
