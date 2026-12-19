"""Match filmed-in-simulation actions to a fresh trace of the same transition."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def audit(d,archive):
    assert d["identical"]
    for k in ("origin","request","image","events"):
        assert d[k]==archive[k]
    fields=d["columns"]
    assert len(set(fields))==len(fields)==26
    assert len(d["rows"])==len(d["events"])==len(d["summary"])==8
    seed=d["settings"]["seed"]
    panel=d["settings"]["panel"]
    for j,(event,rows,summary) in enumerate(zip(d["events"],d["rows"],d["summary"],strict=True)):
        assert rows["id"]==j==event["id"]==summary["id"]
        ticks=[dict(zip(fields,t,strict=True)) for t in rows["trace"]]
        assert len(ticks)==event["ticks"]==summary["ticks"]
        for r in ticks:
            assert bool(r["allow"])==all(r[k]>.5 for k in fields[:7])
        available=[r for r in ticks if r["allow"]]
        assert len(available)==summary["allow"]
        assert summary["typed"]==sum(max(r["tab"],r["enter"])>=.65 for r in ticks)
        assert event["levels"]==summary["typed"]
        for k in ("simple","live","alone"):
            assert summary[k]==sum(max(r[k+"_tab"],r[k+"_enter"])>=.65 for r in available)
        x=ticks[-1]
        yield dict(seed=seed,panel=panel,complete=event["complete"],first=event["first"],
             **summary,**{k:x[k] for k in ("cursor_x","cursor_y","a","b","c","d","overlap",
              "live_tab","live_enter","simple_tab","simple_enter","alone_tab","alone_enter")})


def emit():
    rows=[]
    for path in sorted(report.DATA.glob("v2switchtrace*/trace.json")):
        root=Path(path.parent.name)
        d=report.read(root/"trace.json")
        meta=report.read(root/"settings.json")
        assert all(meta[k]==v for k,v in d["settings"].items())
        assert not meta["updates"] and not meta["os_input"]
        seed=meta["seed"]
        panel=meta["panel"]
        origin=21810197+20011*panel
        prior=Path(f"v2atlasgreet{seed}p{panel:02d}cut")
        assert meta["origin"]==origin and meta["source"]==report.read(prior/"settings.json")["digest"]
        rows.extend(audit(d,report.read(prior/f"workspace_{origin}.json")))
    if rows:
        report.output("switch_trace.csv",rows)


if __name__=="__main__":
    emit()
