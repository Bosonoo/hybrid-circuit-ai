"""Verify the matched introduction lessons and export comparable public scores."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import dialect_run as run
import dialect_counts as scores
import prompter_report as report
from dialect_run import ARMS,MODES,train,place,code
from dialect_counts import rows
from livery_counts import masks
from dialect_cases import KEYS,manifest
from report import output


def export(h,i):
    with patch.multiple(report,train=train,place=place,ARMS=ARMS,MODES=MODES,code=code):
        table=report.export(h,i)
    for fit in table["fits"]:
        a=fit["arm"]
        v=train.read(place(h,i,a)/"fit.json")
        cfg=v["cfg"]
        fit.update(extra_words=cfg["extra_words"],lexical_pieces=cfg["lexical_pieces"],
                   original=cfg["old_material"],middle=v["middle"]["file"],earlier=v["cfg"]["earlier"],
                   at=train.BASE,continued=train.STEPS-train.BASE)
    root=train.read(place(h,i)/"exam.json")["proof"]
    additional=root["additional"]
    assert root["cfg"]["model"]["close"]==train.fingerprint(train.prior.load(h,i,"close")[0].state_dict())
    assert root["cfg"]["tasks"]==train.TEST==train.pin(manifest())
    assert {additional["anchor"]}=={r["original"]for r in table["opposed"]}
    phrases=[]
    for a in MODES:
        for (f,s,m),value,line in zip(KEYS,additional["blocks"],manifest(),strict=True):
            assert value["lines"]==line
            choices=value["observed"][a]
            phrases.append(dict(seed=i,arm=a,frame=f,separator=s,pair=m,messages=line,
                               result=train.pin(choices),**masks(choices)))
    table["phrases"]=phrases
    table["runs"][0].update(fits=train.pin(table["fits"]),test=train.TEST,phrases=train.pin(phrases))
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
        for j in range(0,len(v),1024):output(f"dialect_{k}_{j//1024+1:03d}.csv",v[j:j+1024])
        assert list(rows(k,"dialect"))==v,k
    scores.verify()


if __name__=="__main__":emit(Path(sys.argv[1]))
