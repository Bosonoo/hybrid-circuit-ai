"""Rebuild the original and motor-only release tests without the private archive."""
import argparse
import csv
from collections import defaultdict
import re
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from outturn_count import measure

def data(name):
    with (Path(__file__).resolve().parent/"metrics"/("outturn_"+name+".csv")).open(encoding="utf8",newline="")as f:
        return [{k:int(v)if re.fullmatch("-?[0-9]{1,8}",v)else v for k,v in z.items()}for z in csv.DictReader(f)]


def test():
    assert not sys.flags.optimize
    profiles={v["seed"]:v for v in data("bundles")}
    requests=data("turns")
    assert profiles and requests
    for seed,profile in profiles.items():
        assert 1<=seed<=3 and profile["placement"]==4 and profile["contact"]==275
        assert profile["activity"]==28581 and profile["original"]!=profile["adjusted"]
        assert len(profile["spelling"])==64
    exams=data("exam")
    assert len(exams)*32==len(requests)
    tests=defaultdict(list)
    seen=set()
    for row in exams:
        seed=row["seed"]
        panel=row["panel"]
        ids=(seed,panel)
        arm=row["arm"]
        assert row["policy"]==profiles[seed]["original"if arm=="prior"else "adjusted"]
        assert row["cases"]==8 and row["ticks"]>0
        subset=[z for z in requests if (z["seed"],z["panel"],z["arm"])==(seed,panel,arm)]
        assert len(subset)==32
        for v in subset:
            assert v["case"]in range(12,20)and v["turn"]in range(4)
            assert v["peer"]==(v["case"]>=16)
            assert v["first_move"]<=v["motion"]<=v["active"]
            assert v["raw"]==int(v["silent"]and bool(v["active"]or v["extra"]))
            assert v["effect"]==int(v["silent"]and
                (v["applied"]or v["attempts"]or v["typed"]or v["submitted"])>0)
        if ids in seen:continue
        seen.add(ids)
        pairs,counts,delta=measure(requests,seed,panel)
        tests["pairs"].extend(pairs)
        tests["counts"].extend(counts)
        tests["decision"].append(delta)
    assert len(exams)==2*len(seen)
    for k,table in tests.items():assert table==data(k)
    print("OUTTURN",len(exams),"attempts",len(requests),"turns",
            sum(r["contact"]for r in tests["decision"]),"passed adjusted",
            sum(r["strict"]for r in tests["decision"]),"passed original rule")


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--public",action="store_true",required=True)
    a.parse_args()
    test()
