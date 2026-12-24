"""ROLELENS. Recalculate reported comparisons on the WRITELINK cases."""
import csv
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rolelens_totals import tally


def table(key):
    rows=[]
    for path in sorted(Path(__file__).resolve().with_name("metrics").glob(key+"_??.csv")):
        with path.open(encoding="utf-8-sig",newline="")as f:
            rows.extend({k:int(v)if v.lstrip("-").isdigit()and len(v)<10 else v
                         for k,v in row.items()}for row in csv.DictReader(f))
    return rows


def test():
    assert not sys.flags.optimize
    official={(z["seed"],z["form"],z["j"],z["d"]):z for z in table("writelink_items")if z["arm"]=="twice"}
    t=defaultdict(list)
    for k in ("drafts","reads","fits","runs","panels_seen"):t[k]=table("rolelens_"+k)
    seeds=[z["seed"]for z in t["runs"]]
    assert len(set(seeds))==len(seeds)and set(seeds)<={1,2,3}
    assert len(t["fits"])==len(t["panels_seen"])==len(seeds)*12
    for z in t["fits"]:
        assert z["n"]==1024 and len(z["source"])==len(z["project"])==len(z["mean"])==64
        assert all(0<=z[k]<1025 for k in ("job_same","tool_same","effect_same","job_blind","tool_blind","effect_blind"))
    for z in t["drafts"]:
        key=z["seed"],z["form"],z["j"],z["d"]
        old=official[key]
        assert old["role"]==z["story"]and old["tool"]==z["tool"]and old["signal"]==z["signal"]
        if z["form"]=="return":
            other=official[z["seed"],"transfer",z["j"],z["d"]]
            assert z["original"]==other["role"]and int(old["fingerprint"]!=other["fingerprint"])==z["changed"]
    for i in seeds:tally(t,i)
    assert t["panels"]==table("rolelens_panels")and t["decision"]==table("rolelens_decision")
    print("ROLELENS",len(seeds),"seeds",len(t["drafts"]),"story checks",len(t["reads"]),"reads")


if __name__=="__main__":test()
