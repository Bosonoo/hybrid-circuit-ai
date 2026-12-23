"""Discarded CLAUSEWAY examiner, preserved separately for accountability."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import clauseway_run as original
from clauseway_scores import FIELDS


def emit():
    assert not sys.flags.optimize
    h=report.DATA.resolve()
    root=original.folder(h,"barebriefbase",1)
    assert not (root/"result.json").exists()
    assert sorted(f.name for f in root.glob("*.json"))==["case00.json","case12.json","settings.json"]
    cfg=report.read((root/"settings.json").relative_to(h))
    assert (cfg["actor"],cfg["seed"])==("barebriefbase",1)
    mark=original.digest(root/"settings.json")
    assert all(original.digest(Path(__file__).with_name(name+".py"))==value for name,value in cfg["script"].items())
    rows=[]
    for j in (0,12):
        f=root/("case%02d.json"%j)
        q=report.read(f.relative_to(h))
        assert q["seal"]==mark and len(q["rows"])==3
        for site,z in enumerate(q["rows"]):
            assert z["site"]==site and z["script"]==j//4
            assert set(z["outputs"])==set(original.study.ARMS)
            for arm in original.study.ARMS:
                item=z["outputs"][arm]
                assert item is None or set(item)==set(FIELDS)
                row=dict(actor=cfg["actor"],seed=1,j=j,site=site,arm=arm,present=int(item is not None),
                     accepted=0,reason="answer_clock",case=original.digest(f),settings=mark,source=cfg["source"])
                row.update({k:z[k]for k in "plan route sent turn wanted".split()})
                row.update({k:(item[k]if item is not None else (""if k=="trace"else -1))for k in FIELDS})
                rows.append(row)
    assert len(rows)==24
    report.output("clauseway_excluded.csv",rows)


if __name__=="__main__":
    emit()
