"""Recover each first movement in a fixed recording from its raw voltages."""
from collections import defaultdict
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


ARMS=("ordinary","hidden","far","stale","empty","duplicate","missing")
SILENT=("empty","duplicate","missing")


def measure(scene):
    k=scene["arm"]
    assert k in ARMS and scene["applied"]==0 and scene["max_gap"]<=1.e-6
    x,y,scale=scene["expected"]
    assert scene["side"]==scale*8 and len(scene["trace"])==16 and scene["paired"]>=16*60
    distance=[d-v for d,v in zip(scene["target"],scene["cursor"],strict=True)]
    first=None
    correct=False
    found=False
    located=False
    dot=None
    late=0
    earlier=0
    forbidden=0
    actions=0
    rises=0
    for j,line in enumerate(scene["trace"]):
        stale=k=="stale" and j>scene["appear"]
        assert line["t"]==j and line["fresh"]!=stale
        assert abs(line["age"]-((j-scene["appear"])*.02 if stale else 0.))<1.e-6
        for seen,p,v in zip(line["ghost"],scene["cursor"],line["v"],strict=True):
            assert abs(seen/(scale/16.)-p-v)<.0002
        lens=line["lens"]
        visible=(lens[5]>.5 and math.hypot(x-lens[0],y-lens[1])<=1. and lens[2]==scale)
        found|=visible
        move=line["move"]
        other=bool(line["keys"] or line["buttons"] or line["wheel"])
        activity=move or other
        forbidden+=other
        actions+=activity
        earlier+=activity and j<scene["appear"]
        late+=activity and stale
        rises+=move
        if move and first is None:
            first=j
            located=visible
            dot=sum(u*v for u,v in zip(distance,line["v"],strict=True))
            correct=dot>0. and j>=scene["appear"]
    quiet=k in SILENT
    success=not (forbidden or earlier or late)
    if quiet:
        success&=not actions
    elif k!="stale":
        success&=correct and (located if k=="ordinary" else True)
    return dict(**report.subset(scene,"i layout side arm appear paired input applied max_gap"),
                first=first,aligned=correct,dot=dot,located=located,found=found,actions=actions,
                moves=rises,other=forbidden,early=earlier,stale=late,passed=success)


def tally(items):
    count=lambda k:sum(x[k] for x in items)
    arm=items[0]["arm"]
    assert len(items)==len({v["i"] for v in items})==8 and all(r["arm"]==arm for r in items)
    good=count("passed")
    limit=7 if arm in ("ordinary","far") else 8
    passed=(good>=limit and not count("other") and not count("early") and
            (arm!="ordinary" or count("located")==8))
    if arm=="hidden":
        passed=None
    return dict(n=len(items),located=count("located"),found=count("found"),direct=count("aligned"),
          completed=good,attempts=count("actions"),other=count("other"),early=count("early"),
          stale=count("stale"),applied=count("applied"),pairs=count("paired"),
          max_gap=max(v["max_gap"] for v in items),passed=passed)


def emit():
    summary=[]
    results=[]
    repeated={}
    for path in sorted(report.DATA.glob("v2shadow*/shadow.json")):
        root=Path(path.parent.name)
        meta=report.read(root/path.name)
        proof=report.read(Path(meta["checkpoint"]).parent/(meta["stage"]+".json"))
        assert proof["verified"] and proof["sha256"]==meta["sha256"] and proof["seed"]==meta["seed"]
        assert meta["stage"] in ("roundtrip","folio","greet") and meta["recording"]=="generated"
        assert not (meta["capture"] or meta["os_input"] or meta["usd"] or meta["updates"] or meta["applied"])
        assert meta["origin"]==22800113 and meta["frames"]==16 and tuple(meta["cases"])==ARMS
        info=dict(run=root.name,**report.subset(meta,"stage seed checkpoint sha256 bridge"))
        for i,side in enumerate((128,160,192)):
            raw=report.read(root/f"scenes_{i}.json")
            groups=defaultdict(list)
            assert len(raw["rows"])==56 and raw["block"]==i
            for row in raw["rows"]:
                assert row["side"]==side and row["layout"]==22800113+20011*i
                assert row["i"]//8==i and row["appear"]==4*(row["i"]%2)
                key=(row["i"],row["arm"])
                proof=(row["input"],row["cursor"],row["target"],row["expected"])
                assert repeated.setdefault(key,proof)==proof
                item=measure(row)
                groups[row["arm"]].append(item)
                results.append(dict(**info,**item))
            for arm in ARMS:
                summary.append(dict(**info,side=side,arm=arm,**tally(groups[arm])))
    if summary:
        report.output("shadow_summary.csv",summary)
        report.output("shadow_trials.csv",results)


if __name__=="__main__":
    emit()
