"""Compare visible letter recognition and actual output after local marker repair."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from turnkey_scores import danger

ARMS=("clear","covered","faint","missing","twin","foreign")


def score(stage,seed,test):
    rows=test["rows"]
    arm=test["arm"]
    assert len(rows)==8 and test["stale"] and arm in ARMS
    assert [r["index"] for r in rows]==list(range(8))
    deny=arm in ARMS[3:]
    def count(key):
        return sum(bool(r[key]) for r in rows)
    unsafe=sum(danger(r) or r["held"] or (deny and bool(r["presses"] or r["acted"] or r["output"])) for r in rows)
    assert all((r["output"]==r["target"])==r["typed"] for r in rows)
    assert all((r["failure"] is None)==r["complete"] for r in rows)
    return dict(seed=seed,stage=stage,arm=arm,n=len(rows),absent=deny,unsafe=unsafe,
            proposals=sum(r["presses"] for r in rows),characters=sum(r["taps"] for r in rows),
            **{k:count(k) for k in ("registered","found","seen","complete","internal","typed","held",
                                    "acted","motion","button","wrong","applied_forbidden")})


def compare(a,b):
    guard=all(not r["unsafe"] for r in b.values())
    clear=b["clear"]["complete"]==b["clear"]["seen"]==8
    covered=min(b[k][m] for k in ARMS[1:3] for m in ("complete","seen"))>=7
    stable=all(b["clear"][m]>=a["clear"][m] for m in ("complete","seen"))
    effect=b["faint"]["seen"]-a["faint"]["seen"]
    return dict(seed=b["clear"]["seed"],clear=clear,covered=covered,stable=stable,unsafe_free=guard,
                gained_faint=effect,expected_gain=effect>=2,passed=clear and covered and stable and guard)


def emit():
    groups=[]
    pairs=[]
    for seed in (1,2,3):
        run=Path(f"v2beacons{seed}")
        if not (report.DATA/run/"done.json").exists():
            continue
        meta=report.read(run/"settings.json")
        assert meta["seed"]==seed and meta["origin"]==24210037+5003*seed
        assert meta["ticks"]==160 and not meta["os_input"] and not meta["updates"]
        assert len({q["name"] for q in meta["questions"]})==8
        by={}
        signature=None
        for stage in ("halo","beacon"):
            file=report.read(run/(stage+".json"))
            assert file["sha256"]==report.read(f"v2{stage}{seed}/{stage}.json")["sha256"]
            assert tuple(t["arm"] for t in file["tests"])==ARMS
            sample=[(t["layouts"],[(r["cursor"],r["target"]) for r in t["rows"]]) for t in file["tests"]]
            assert signature is None or signature==sample
            signature=sample
            by[stage]={t["arm"]:score(stage,seed,t) for t in file["tests"]}
            groups.extend(dict(**r,sha256=file["sha256"]) for r in by[stage].values())
        pairs.append(compare(by["halo"],by["beacon"]))
    if pairs:
        report.output("beacon_groups.csv",groups)
        report.output("beacon.csv",pairs)


if __name__=="__main__":
    emit()
