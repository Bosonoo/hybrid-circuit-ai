"""Require full agreement between a packed run and its existing eager control."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def match(old,new):
    assert set(old)==set(new)
    return [k for k in old if k!="seconds" and old[k]!=new[k]]


def compare(before,after):
    a=report.read(before+"/bell_session.json")
    b=report.read(after+"/bell_session.json")
    assert b["device"]==a["device"]=="cuda"
    assert b["sha256"]==a["sha256"] and b["arm"]==a["arm"] and b["origin"]==a["origin"]
    assert not match({k:v for k,v in a.items() if k!="readings"},{k:v for k,v in b.items() if k!="readings"})
    proof=report.read(after+"/graph.json")
    results=[]
    for x,y,log in zip(a["readings"],b["readings"],proof["audit"],strict=True):
        assert x["proof"]==y["proof"]
        file="/"+x["clock"]+"_"+x["case"]+".json"
        prior=report.read(before+file)
        new=report.read(after+file)
        gap=sorted(set(match(prior,new)+match(x,y)))
        results.append(dict(seed=a["seed"],arm=a["arm"],clock=x["clock"],case=x["case"],
                    before=before,after=after,elapsed=x["seconds"],packed=y["seconds"],
                    ticks=x["ticks"],different=" ".join(gap),**log,verified=not gap and not proof["blocked"]
                    and log["compared"]==10 and log["mismatch"] is None and log["replayed"]==x["ticks"]))
    return results


def emit():
    if not (report.DATA/"v2proofblocks3/bell_session.json").exists():
        return
    rows=compare("v2dualdevbase3original","v2proofblocks3")
    assert len(rows)==8
    report.output("bell_proof.csv",rows)
    print("eager matched",sum(r["verified"] for r in rows),len(rows))


if __name__=="__main__":
    emit()
