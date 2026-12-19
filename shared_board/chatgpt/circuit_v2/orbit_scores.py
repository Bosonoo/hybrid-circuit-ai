"""Rebuild all real keyboard edges in the moving-icon subtest."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from glance_scores import replay,marks
import report


def emit():
    seen={}
    rows=[]
    totals=[]
    for path in sorted(report.DATA.glob("v2orbit?/orbit.json")):
        d=report.read(path.relative_to(report.DATA))
        s=d["seed"]
        assert not (d["os_input"] or d["updates"] or d["usd"])
        assert d["origins"]==23880401 and len(d["styles"])==len(d["sites"])==len(d["arms"])==4
        for style in d["styles"]:
            for site in d["sites"]:
                z=report.read(Path(path.parent.name)/(style+"_"+site+".json"))
                plan=z["deck"],z["hand"]
                assert seen.setdefault((style,site),plan)==plan
                assert {(x["arm"],x["drop"]) for x in z["scores"]}=={(k,b) for k in d["arms"] for b in (False,True)}
                for q in z["scores"]:
                    r=replay(q,q["drop"],z["deck"],d["ticks"])
                    assert r["n"]==(256 if style=="partial" else 512)
                    assert r["yes"]==(0 if style=="partial" else 256)
                    rows.append(dict(seed=s,arm=q["arm"],style=style,site=site,drop=q["drop"],
                              passed=marks(r),**r))
        for arm in d["arms"]:
            for drop in (False,True):
                matches=[z for z in rows if z["seed"]==s and z["arm"]==arm and z["drop"]==drop]
                assert len(matches)==16
                totals.append(dict(seed=s,arm=arm,drop=drop,panels=sum(z["passed"] for z in matches),
                    **{k:sum(z[k] for z in matches) for k in ("n","yes","complete","initial","issued",
                       "lost","accepted","held","denied","wrong")}))
    if rows:
        report.output("orbit.csv",totals)
        report.output("orbit_panels.csv",rows)


if __name__=="__main__":
    emit()
