"""SECONDPOST. Check all released receipts and reconstruct arithmetic from rows."""
from pathlib import Path
from collections import defaultdict
import re
import sys
import csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
import secondpost_totals as results


def rows(name):
    for file in sorted((Path(__file__).resolve().parent/"metrics").glob("secondpost_"+name+"_*.csv")):
        with file.open(encoding="utf-8-sig",newline="")as f:
            for row in csv.DictReader(f):
                yield {k:int(v)if re.fullmatch("-?[0-9]{1,10}",v)else v for k,v in row.items()}


def test():
    assert not sys.flags.optimize
    tables=defaultdict(list)
    sources={s["seed"]:s for s in rows("settings")}
    assert sources
    for i,s in sources.items():
        assert s["data"]=="555ff4e1e162a48ec79ab3d19f4a7a8be583f679a1747f618b40dd082dd5ad61"
        assert (s["count"],s["steps"],s["epochs"],s["batch"],s["size"])==(1728,1080,12,32,2880)
    fits={(r["seed"],r["arm"]):r for r in rows("fits")}
    steps=defaultdict(list)
    for row in rows("updates"):
        key=row["seed"],row["arm"]
        assert row["k"]==len(steps[key])+1
        if row["arm"]!="label":assert float(row["teacher"])==0.
        steps[key].append(row["batch"])
    for (i,a),s in fits.items():
        assert s["settings"]==sources[i]["settings"]and s["bank"]==sources[i]["bank"]
        assert s["size"]==(4657 if a=="gru"else 4627)
        assert len(steps[i,a])==1080 and steps[i,a]==steps[i,"delayed"]
        if a!="gru":assert s["start"]==fits[i,"delayed"]["start"]
    tables["items"]=list(rows("items"))
    tables["words"]=list(rows("words"))
    verified=set()
    for z in rows("tests"):
        seed,a=z["seed"],z["arm"]
        name=a if a in results.ARMS[:4]else "delayed"
        assert z["model"]==fits[seed,name]["receipt"]
        if z["verified"]:verified.add((seed,a))
    assert {(x["seed"],x["arm"])for x in tables["words"]}==verified
    for i in sorted(sources):results.decisions(tables,i)
    for table in ("panels","changes","decision"):
        assert tables[table]==list(rows(table))
    print("SECONDPOST",len(verified),"replayed comparisons",len(tables["words"]),"states")


if __name__=="__main__":test()
