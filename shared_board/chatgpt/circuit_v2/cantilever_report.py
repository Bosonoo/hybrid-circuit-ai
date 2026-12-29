"""CANTILEVER. Verify every observed score, earlier duty and restart."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cantilever_run as run
import cantilever_counts as scores
import prompter_report as report
from cantilever_run import ARMS,MODES,train,place,code
from cantilever_counts import rows
from cantilever_material import origin,read,sha,pin
from report import output


def export(h,i):
    with patch.multiple(report,train=train,place=place,ARMS=ARMS,MODES=MODES,code=code):
        table=report.export(h,i)
    meta=read(place(h,i)/"material.json")
    x=read(place(h,i)/"exam.json")["proof"]
    assert x["cfg"]["origin"]==pin(meta)and meta["cfg"]==origin(h,i)
    raw=train.load(h,i,"control")[1]
    assert x["cfg"]["model"]["control"]==raw["rows"][-1]["writer"]
    assert meta["cfg"]["raw"]==pin(raw["cfg"])and meta["cfg"]["proof"]==raw["mark"]["file"]
    for fit in table["fits"]:
        a=fit["arm"]
        v=read(place(h,i,a)/"fit.json")
        assert v["cfg"]["raw_material"]==raw["cfg"]["material"]
        fit.update(mid1=v["early"]["file"],mid2=v["mid"]["file"],control=raw["mark"]["file"],
                    sensor=pin(meta),raw=v["cfg"]["raw_material"],starter=meta["cfg"]["actor"],
                    cache_ms=sum(p["ms"]for p in meta["parts"]))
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
        for j in range(0,len(v),1024):output(f"cantilever_{k}_{j//1024+1:03d}.csv",v[j:j+1024])
        assert list(rows(k,"cantilever"))==v,k
    scores.verify()


if __name__=="__main__":emit(Path(sys.argv[1]))
