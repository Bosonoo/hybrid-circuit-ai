"""Audit all delivered key codes, separately from the original threshold."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ordered_scores import read


def emit():
    audits=[]
    keys=[]
    for file in sorted(report.DATA.glob("v2tileproof*/settings.json")):
        m=read(file)
        assert m["privileged"] and not m["os_input"] and not m["usd"]
        base=dict(run=file.parent.name,**report.subset(m,"seed previous checkpoint digest tolerance"))
        for test in m["tests"]:
            p=file.parent/f"audit_{test}.json"
            if not p.is_file():
                continue
            z=read(p)
            s=z["summary"]
            assert s["variant"]==test
            a=read(report.DATA/m["previous"]/f"feedback_{z['origin']}_{test}.json")
            rows=z["rows"]
            assert z["digest"]==a["entered"]
            assert len(rows)==len(set(x["code"] for x in rows))==64
            assert s["old"]==sum(x["before"] for x in rows)==a["stats"]["assigned"]
            assert s["active"]==sum(x["active"] for x in rows)
            assert s["duplicated"]==sum(x["duplicate"] for x in rows)
            assert s["maximum"]==max(x["gap"] for x in rows)
            assert s["old_passed"]==a["stats"]["passed"]
            assert s["end_match"]==(z["digest"]==z["final"])
            if s["verified"]:
                assert s["tape"] and s["reproduced"] and s["end_match"]
                assert s["maximum"]<=m["tolerance"] and s["active"]==s["expected"]
                assert s["matched"]==s["total"] and not s["wrong_write_tick"] and not s["missing"]
            audits.append(dict(**base,origin=z["origin"],**s,contacts=z["digest"]))
            for x in rows:
                keys.append(dict(**base,origin=z["origin"],variant=test,**x))
    if audits:
        report.output("tile_audits.csv",audits)
        report.output("tile_rows.csv",keys)


if __name__=="__main__":
    emit()
