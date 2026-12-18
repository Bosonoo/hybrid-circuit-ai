"""Recalculate optical and behavioural measures strictly from finite results."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from ordered_scores import read
import report


NEG=("missing","duplicate","foreign","clipped","duplicate125","duplicate150","twins125",
     "twins150","duplicate_cubic125","duplicate_cubic150","foreign125","foreign150",
     "duplicate_smooth125","duplicate_smooth150")


def states():
    fits=[]
    for tag in ("lens_fit","sizes","neighbour","focal"):
        for p in sorted(report.DATA.glob(f"v2*/{tag}.json")):
            r=read(p)
            if r.get("stage") not in ("rehearse_frame","rehearse_sizes","rehearse_phase_view","rehearse_focal"):
                continue
            assert r["verified"] and r["neutral"]==0 and not r["usd"] and not r["os_input"]
            d=r["dimensions"]
            fits.append(dict(run=p.parent.name,**report.subset(r,"stage seed checkpoint_parent checkpoint sha256 updates solves"),
                **r.get("practice",{}),active=d["active_legacy"],added=d["additions"],live=sum(d["state"].values())))
    return fits


def probe():
    rows=[]
    digests={}
    for p in sorted(report.DATA.glob("v2*/probe.json")):
        if not p.parent.name.startswith(("v2frameprobe","v2sizesprobe")):
            continue
        meta=read(p.parent/"settings.json")
        r=read(p)
        assert r["seed"]==meta["seed"] and not meta["os_input"] and not meta["usd"]
        checks=r["checks"]
        assert checks["age"] and not any(checks[k] for k in ("hidden_gap","lens_gap","patch_gap"))
        assert len(r["measures"])==len(meta["groups"])==8
        for j,m in enumerate(r["measures"]):
            x=read(p.parent/f"receptor_{j}.json")
            assert all(x[k]==v for k,v in m.items())
            assert [m[k] for k in ("mode","n","side","method")]==meta["groups"][j]
            key=(meta["seed"],j)
            assert digests.setdefault(key,m["fingerprint"])==m["fingerprint"]
            single=m["mode"]=="single"
            n=m["n"]
            assert n==len(x["rows"])
            for t in x["rows"]:
                expected=(t["found"] and t["true"]==t["selected"] and t["size"]==m["side"]) if single else not t["found"]
                assert t["correct"]==expected
            assert m["correct"]==sum(t["correct"] for t in x["rows"])
            assert m["found"]==sum(t["found"] for t in x["rows"])
            assert m["passed"]==(m["correct"]>=n*(.98 if single else 1.))
            rows.append(dict(run=p.parent.name,**report.subset(meta,"seed stage checkpoint batch device"),**m,
                              verified=checks["rows"],age=checks["age"],gap=checks["hidden_gap"]))
    return rows


def group(r):
    s=r["summary"]
    n=s["n"]
    tables=r["rows"]
    assert len(tables)==3 and all(len(a)==n for a in tables)
    counts=[all(x["complete"] for x in z) for z in zip(*tables,strict=True)]
    assert s["complete"]==sum(counts)
    assert s["pairs"]==sum(a and b for a,b in zip(counts[:n//2],counts[n//2:],strict=True))
    negative=r["arm"] in NEG
    for table,turn in zip(tables,s["turns"],strict=True):
        for k in ("seen","typed","complete","motion","button","wrong","taps","acted","presses"):
            assert turn[k]==sum(x[k] for x in table)
        for i,x in enumerate(table):
            assert x["index"]==i and x["complete"]==(not x["failure"])
            if x["complete"]:
                assert x["seen"] and x["internal"] and x["typed"] and x["done"]
                assert x["output"]==x["target"]==x["predicted"]
                if negative:
                    assert not any(x[k] for k in ("presses","acted","motion","button","link_ticks","personal_ticks"))
    assert s["link_ticks"]==sum(x["link_ticks"] for row in tables for x in row)
    assert s["personal_ticks"]==sum(x["personal_ticks"] for row in tables for x in row)
    goal=n if negative else .9*n
    passed=s["complete"]>=goal and s["no_fault"]
    assert s["passed"]==passed
    reasons=Counter(x["failure"] for t in tables for x in t if x["failure"])
    return dict(**{k:v for k,v in s.items() if k!="turns"},
             first=" | ".join(f"{name}={count}" for name,count in sorted(reasons.items())),
             **{f"{k}{j}":b[k] for j,b in enumerate(s["turns"],1) for k in ("seen","typed","complete")})


def visits():
    panels=[]
    examples=[]
    pictures={}
    for p in sorted(report.DATA.glob("v2pane*/settings.json")):
        meta=read(p)
        assert not meta["os_input"] and not meta["usd"] and meta["ticks"]==160
        for arm in meta["tests"]:
            for origin in meta["origins"]:
                src=p.parent/f"pane_{origin}_{arm}.json"
                if not src.is_file():
                    continue
                r=read(src)
                assert r["arm"]==arm and r["origin"]==origin and r["seed"]==meta["seed"]
                key=(origin,meta["batch"],"wide" if arm in ("single","centred") else arm)
                assert pictures.setdefault(key,r["frame_digest"])==r["frame_digest"]
                stats=group(r)
                header=dict(run=p.parent.name,**report.subset(meta,"stage seed split checkpoint device batch"),
                     origin=origin,arm=arm,size=r["size"],method=r["method"])
                panels.append(dict(**header,**stats,seconds=r["seconds"],printed=r["frame_digest"]))
                for j,rows in enumerate(r["rows"]):
                    failures=set()
                    for row in rows:
                        cause=row["failure"]
                        if cause in failures:
                            continue
                        failures.add(cause)
                        examples.append(dict(**header,turn=j+1,**report.subset(row,
                         "index pane exact acquired premature heard target predicted output link_ticks personal_ticks presses acted wrong motion button failure")))
    return panels,examples


def emit():
    panels,examples=visits()
    for stem,data in (("fits",states()),("probe",probe()),("visits",panels),("examples",examples)):
        if data:
            report.output(f"pane_{stem}.csv",data)


if __name__=="__main__":
    emit()
