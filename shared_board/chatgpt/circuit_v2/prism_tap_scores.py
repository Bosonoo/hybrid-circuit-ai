"""Recount incoming confidence, actual search and physical events independently."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def measurements(data):
    t=data["trace"]
    assert data["ticks"]==48 and data["delta"]==0. and data["check"]
    assert not data["os_input"] and not data["updates"]
    assert all(len(rows)==8 and all(len(row)==48 for row in rows) for rows in t.values())
    for i in range(8):
        def count(k):
            return sum(z[0]>=.5 for z in t[k][i])
        assert count("tapped")==48
        yield dict(stage=data["stage"],seed=data["seed"],index=i,sha256=data["reference"],
                   beats=48,max_rgb_error=max(z[0] for z in t["error"][i]),
                   tied=sum(z[2]==z[3]==49 for z in t["before"][i]),
                   single=sum(z[2]==49 and z[3]==0 for z in t["enhanced"][i]),
                   at_white=sum(z==[51.,8.,49.,0.] for z in t["enhanced"][i]),
                   **{k:count(k) for k in ("confidence","adjusted","tune","seek","motion","proposed","applied")})


def emit():
    rows=[]
    for stage in ("greet","lantern"):
        for seed in (1,2,3):
            p=Path(f"v2prismcheck{stage}{seed}")/"prism.json"
            if not (report.DATA/p).is_file():
                continue
            d=report.read(p)
            assert stage==d["stage"] and seed==d["seed"]
            assert report.read(f"v2{stage}{seed}/{stage}.json")["sha256"]==d["reference"]
            rows.extend(measurements(d))
    if rows:
        report.output("prism_readings.csv",rows)
        report.output("prism_white.csv",[r for r in rows if r["index"]==6])


if __name__=="__main__":
    emit()
