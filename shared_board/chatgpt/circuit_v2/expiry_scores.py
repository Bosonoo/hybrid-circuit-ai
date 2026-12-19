"""V2BREAK keyboard. Score raw events separately from independent hard stop."""
from pathlib import Path
from hashlib import sha256
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def assess(seed):
    tag=Path(f"v2break{seed}")
    ref=Path(f"v2leafanswerfull{seed}")/"result.json"
    m=report.read(tag/"result.json")
    linked=report.read(ref)
    cold=linked["records"]["copy_cold"]
    assert m["seed"]==linked["seed"]==seed and m["identical"]==len(cold)==64
    assert not m["os_input"] and not linked["os_input"]
    assert m["reference"]==sha256((report.DATA/ref).read_bytes()).hexdigest()
    assert all(m[k]==linked[k] for k in ("body","language"))
    assert m["cold_held"]==sum(r["held"] for r in cold)
    assert m["cold_edges"]==sum(r["applied"] for r in cold)
    assert m["cold_end"]==cold[0]["ticks"]
    out=[]
    for label,r in zip(("cold","clean","wrong","missing"),m["records"],strict=True):
        assert r["n"]==64 and r["label"]==label
        for k in ("held","proposed","over_two","unreleased","crashed","crash_attempts"):
            assert type(r[k]) is int and 0<=r[k]<=64
        assert r["held"]==r["crash_attempts"] and r["over_two"]>=r["proposed"]
        assert r["held"]==(m["cold_held"] if label=="cold" else 64)
        out.append(dict(run=tag.name,seed=seed,**r,matched=m["identical"],
                        applied_before=m["cold_edges"] if label=="cold" else 64,
                        frames=260 if label=="cold" else m["first"]+1,
                        guard_ok=(r["unreleased"]==r["crashed"]==0),
                        silent_proposals=r["over_two"]==0,reference=m["reference"]))
    return out


def emit():
    rows=[]
    for i in (1,2,3):
        if (report.DATA/f"v2break{i}"/"result.json").is_file():
            rows.extend(assess(i))
    if rows:
        report.output("break_levels.csv",rows)
    print("verified",len(rows),"expiry branches",sum(r["guard_ok"] for r in rows),"guarded")


if __name__=="__main__":
    emit()
