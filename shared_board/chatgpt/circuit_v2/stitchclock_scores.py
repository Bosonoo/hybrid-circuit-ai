"""STITCHCLOCK. Only synthetic choices, counts, checksums and time."""
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import stitchclock_run as r
from test_stitchclock_public import analyze


def emit():
    t=defaultdict(list)
    for a in r.LAYOUTS:
        for i in (1,2,3):
            d=r.directory(Path(),i,a)
            if not (report.DATA/d/"exam.json").is_file():continue
            first=report.read(d/"exam.json")
            h=first["proof"]
            assert (i,a)==(h["seed"],h["arm"])
            assert h["source"]==r.f.seal(Path(r.__file__).read_bytes())
            src=r.f.place(report.DATA,i,a,"linked")
            assert h["origin"]==r.f.seal((src/"fit.json").read_bytes())
            assert h["replay"]==r.f.seal((src/"repeat.json").read_bytes())
            loaded=int((report.DATA/d/"repeat.json").is_file())
            repeat=-1
            if loaded:
                check=report.read(d/"repeat.json")
                assert check["proof"]==h
                repeat=check["seconds"]
                t["series"].extend(h["rows"])
            t["fits"].append(dict(**{k:v for k,v in h.items()if k!="rows"},confirmed=loaded,
                                seconds=first["seconds"],again=repeat))
    analyze(t)
    for key,rows in t.items():
        if rows:report.output(f"stitchclock_{key}_001.csv",rows)
    print("STITCHCLOCK",len(t["fits"]),len(t["series"]),len(t["timing"]))
