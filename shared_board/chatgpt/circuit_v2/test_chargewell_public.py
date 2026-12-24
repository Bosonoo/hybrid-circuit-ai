"""CHARGEWELL. Join only the public evidence from the two studies, verify results."""
from collections import defaultdict
from pathlib import Path
import sys,csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
import chargewell_totals as stats
from test_secondpostr_public import rows as original


def table(tag):
    base=Path(__file__).resolve().parent/"metrics"
    out=[]
    for j,p in enumerate(sorted(base.glob(f"chargewell_{tag}_??.csv")),1):
        assert p.stem.endswith("_%02d"%j)
        with p.open(encoding="utf-8-sig",newline="")as f:
            out.extend({k:int(v)if len(v)<=10 and v.lstrip("-").isdigit()else v for k,v in z.items()}
                       for z in csv.DictReader(f))
    return out


def test():
    assert not sys.flags.optimize
    t=defaultdict(list)
    tests=table("runs")
    t["output"]=table("output")
    earlier={(z["seed"],z["arm"],z["j"]):z for z in original("words")if z["arm"]in stats.BANKS}
    starts={(z["seed"],z["arm"]):z for z in original("tests")}
    items=defaultdict(dict)
    for z in original("items"):items[z["seed"]][z["j"]]=z
    assert len(t["output"])==2304*len(tests)and len({(z["seed"],z["bank"])for z in tests})==len(tests)
    for z in t["output"]:
        old=earlier[z["seed"],z["bank"],z["j"]]
        assert all(old[k]==z["native_"+k]for k in stats.KINDS)
    for z in tests:
        i=z["seed"]
        bank=z["bank"]
        prev=starts[i,bank]
        assert z["prior"]==prev["exam"]and z["earlier"]==prev["replay"]
        assert len(z["exam"])==len(z["replay"])==64
        stats.tabulate(t,i,bank,items[i])
    assert all(t[k]==table(k)for k in ("panels","decision"))
    print("CHARGEWELL",len(tests),"verified runs",len(t["output"]),"histories including conditions")


if __name__=="__main__":test()
