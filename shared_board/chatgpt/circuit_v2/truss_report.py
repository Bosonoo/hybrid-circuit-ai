"""Verify the longer fits and export comparable public scores."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import truss_run as run
import truss_counts as scores
import prompter_report as report
from truss_run import ARMS,MODES,train,place,code
from truss_counts import rows
from report import output


def export(h,i):
    with patch.multiple(report,train=train,place=place,ARMS=ARMS,MODES=MODES,code=code):
        table=report.export(h,i)
    for fit in table["fits"]:
        a=fit["arm"]
        v=train.read(place(h,i,a)/"fit.json")
        fit.update(middle=v["middle"]["file"],earlier=v["cfg"]["earlier"],
                   at=train.BASE,continued=train.STEPS-train.BASE)
    table["runs"][0]["fits"]=train.pin(table["fits"])
    return table


def emit(h):
    train.setup()
    table={k:[]for k in scores.RAW}
    for i in (1,2,3):
        if not (h/train.ROOT/str(i)/"repeat.json").is_file():continue
        for k,v in export(h,i).items():table[k].extend(v)
    assert table["runs"]
    table.update(scores.total(table))
    for k,v in table.items():
        for j in range(0,len(v),1024):output(f"truss_{k}_{j//1024+1:03d}.csv",v[j:j+1024])
        assert list(rows(k,"truss"))==v,k
    scores.verify()


if __name__=="__main__":emit(Path(sys.argv[1]))
