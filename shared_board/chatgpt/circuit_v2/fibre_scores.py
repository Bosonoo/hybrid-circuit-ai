"""An isolated header can pass even though the complete task fails."""
from itertools import product
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def grade(row):
    assert row["n"]==(row["k"]+2)**2 and row["clear"]==row["n"]
    assert 0<=row["changed"]<=3*row["blind"]
    margin=row["aligned"]-row["offset"]
    fresh=not (row["dim"] and row["k"]==16) or margin>=.1*row["n"]
    return all((fresh,row["aligned"]>=.999*row["n"],not any(row[k] for k in
                   ("new_false","extra","foreign","lost"))))


def emit():
    rows=[]
    markers=[]
    for file in sorted(report.DATA.glob("v2fibre?/fibre.json")):
        d=report.read(file.relative_to(report.DATA))
        seed=d["seed"]
        assert d["origin"]==24160927+5011*seed and d["supplied_view"]
        assert not d["updates"] and not d["os_input"] and not d["usd"]
        assert len(d["rows"])==12 and {(x["k"],x["bright"],x["dim"]) for x in d["rows"]}==set(
            product((16,20,24),(False,True),(False,True)))
        rows.extend(dict(seed=seed,**x,passed=grade(x)) for x in d["rows"])
        amounts={k:sum(x[k] for x in d["rows"]) for k in ("n","clear","raw","aligned","offset",
               "changed","extra","foreign","lost","negative","false","new_false")}
        markers.append(dict(seed=seed,seconds=d["seconds"],**amounts,panels=sum(grade(x) for x in d["rows"])))
    if rows:
        report.output("fibre.csv",rows)
        report.output("fibre_gate.csv",markers)


if __name__=="__main__":
    emit()
