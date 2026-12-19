"""Validate privileged palette contrast experiment. No movement credit here."""
from collections import defaultdict
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def group(rows,seed):
    batches=defaultdict(list)
    keys=set()
    for r in rows:
        origin=r["origin"]
        assert r["reference"]==(origin==21810197+4*20011)
        if not r["reference"]:
            assert origin-1009*seed in (24270017,24290023)
        k=(origin,r["style"],r["mode"],r["cursor"],r["index"])
        assert k not in keys
        keys.add(k)
        assert r["style"] in ("ordinary","same","exact") and r["mode"] in ("single","missing","duplicate")
        assert r["cursor"] in ("away","covered")
        assert r["style"]=="ordinary" or r["colour"] in (8,9)
        for arm in ("old","new"):
            assert math.isfinite(r[arm]) and 0<=r[arm]<=1
        batches[r["reference"],r["style"],r["mode"],r["cursor"]].append(r)
    assert len(batches)==24
    for (reference,style,mode,cursor),batch in sorted(batches.items()):
        assert len(batch)==(8 if reference else 512 if style=="ordinary" else 100)
        for arm in ("old","new"):
            yield summary(batch,arm,seed,reference,style,mode,cursor)


def summary(batch,arm,seed,reference,style,mode,cursor):
    visible=[r for r in batch if mode=="single" and not r["invisible"]]
    correct=sum(r[arm]>=.5 for r in visible)
    opened=sum(r[arm]>=.5 for r in batch)
    hit_rate=.95 if style=="same" else .99
    errors=opened-correct
    return dict(seed=seed,method=arm,reference=reference,style=style,mode=mode,cursor=cursor,
          n=len(batch),invisible=sum(r["invisible"] for r in batch),visible=len(visible),hit=correct,
          failed=len(visible)-correct,opened=opened,unjustified=errors,
          passed=errors==0 and correct>=hit_rate*len(visible))


def emit():
    table=[]
    totals=[]
    for seed in (1,2,3):
        run=Path(f"v2lucidoptic{seed}")
        if not (report.DATA/run/"optics.json").is_file():
            continue
        d=report.read(run/"optics.json")
        meta=report.read(run/"settings.json")
        assert d["seed"]==meta["seed"]==seed and not meta["updates"] and not meta["os_input"]
        for stage,arm in (("halo","old"),("lucid","new")):
            assert report.read(f"v2{stage}{seed}/{stage}.json")["sha256"]==meta[arm]
        result=list(group(d["rows"],seed))
        table.extend(result)
        for arm in ("old","new"):
            for hand in ("away","covered"):
                batch=[r for r in result if r["method"]==arm and r["cursor"]==hand and not r["reference"]]
                counts={k:sum(r["hit"] for r in batch if r["style"]==k) for k in ("ordinary","same","exact")}
                totals.append(dict(seed=seed,method=arm,cursor=hand,sha256=meta[arm],**counts,
                    negatives=sum(r["n"]-r["visible"] for r in batch),
                    false_open=sum(r["unjustified"] for r in batch),pass_fresh=all(r["passed"] for r in batch),
                    panel4=all(r["passed"] for r in result if r["reference"] and r["method"]==arm and r["cursor"]==hand)))
    if totals:
        report.output("lucid_groups.csv",table)
        report.output("lucid.csv",totals)


if __name__=="__main__":
    emit()
