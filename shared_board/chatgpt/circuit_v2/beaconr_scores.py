"""Paired replay at the stale frame and new positions with disjoint names."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from beacon_scores import ARMS,score,compare
import report


def check(seed):
    here=Path(f"v2beaconr{seed}")
    prior=Path(f"v2beacons{seed}")
    meta=report.read(here/"settings.json")
    origin=report.read(prior/"settings.json")
    base=report.read(prior/"beacon.json")
    assert meta["sha256"]==base["sha256"]==report.read(f"v2beacon{seed}/beacon.json")["sha256"]
    assert meta["ticks"]==origin["ticks"]==160 and meta["seed"]==origin["seed"]==seed
    assert not meta["os_input"] and not meta["updates"]
    results=[]
    summary=[]
    names=set()
    for k in range(2):
        old=report.read(here/"panel_1_0.json") if k else {**origin,"tests":base["tests"]}
        new=report.read(here/f"panel_{k}_1.json")
        assert new["steady"] and not old.get("steady",False)
        assert old["origin"]==new["origin"]==24210037+5003*seed+k*830003
        assert old["questions"]==new["questions"]
        fresh={v["name"] for v in old["questions"]}
        assert len(fresh)==8 and not names&fresh
        names|=fresh
        assert tuple(t["arm"] for t in new["tests"])==ARMS
        a={}
        b={}
        losses=0
        for x,y in zip(old["tests"],new["tests"],strict=True):
            arm=x["arm"]
            assert arm==y["arm"] and x["layouts"]==y["layouts"]
            a[arm]=score("beacon",seed,x)
            b[arm]=score("beaconr",seed,y)
            for f,q in zip(x["rows"],y["rows"],strict=True):
                assert (f["target"],f["cursor"])==(q["target"],q["cursor"])
                losses+=bool(f["complete"] and not q["complete"])
            for row in (a[arm],b[arm]):
                results.append(dict(**row,course=k,sha256=meta["sha256"]))
        test=compare(a,b)
        summary.append(dict(seed=seed,course=k,unsafe=sum(m["unsafe"] for m in b.values()),
             previous_lost=losses,clear=b["clear"]["complete"],covered=b["covered"]["complete"],
             faint=b["faint"]["complete"],old_faint=a["faint"]["complete"],
             seen_faint=b["faint"]["seen"],passed=test["passed"] and not losses))
    return summary,results


def emit():
    summary=[]
    groups=[]
    for seed in (1,2,3):
        if (report.DATA/f"v2beaconr{seed}"/"done.json").exists():
            s,g=check(seed)
            summary.extend(s)
            groups.extend(g)
    if summary:
        report.output("beaconr.csv",summary)
        report.output("beaconr_groups.csv",groups)


if __name__=="__main__":
    emit()
