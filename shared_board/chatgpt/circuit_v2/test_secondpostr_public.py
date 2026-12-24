"""SECONDPOSTR. Check all released receipts and reconstruct arithmetic from rows."""
from pathlib import Path
from collections import defaultdict
import re
import sys
import csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
import secondpostr_totals as results


def rows(name):
    for file in sorted((Path(__file__).resolve().parent/"metrics").glob("secondpostr_"+name+"_*.csv")):
        with file.open(encoding="utf-8-sig",newline="")as f:
            for row in csv.DictReader(f):
                yield {k:int(v)if re.fullmatch("-?[0-9]{1,10}",v)else v for k,v in row.items()}


def test():
    assert not sys.flags.optimize
    tables=defaultdict(list)
    sources={s["seed"]:s for s in rows("settings")}
    assert sources
    for i,s in sources.items():
        assert s["data"]=="60bf769f2a5f3e5cb08bb9e16ad2d6a89f087e3c70405c2acf60caab8578b8bf"
        assert (s["count"],s["steps"],s["epochs"],s["batch"],s["size"])==(2304,1080,12,32,2880)
    fits={(r["seed"],r["arm"]):r for r in rows("fits")}
    steps=defaultdict(list)
    for row in rows("updates"):
        key=row["seed"],row["arm"]
        assert row["k"]==len(steps[key])+1
        if row["arm"]!="label":assert float(row["teacher"])==0.
        steps[key].append(row["batch"])
    for (i,a),s in fits.items():
        assert s["settings"]==sources[i]["original"if a=="delayed"else"settings"]and s["bank"]==sources[i]["bank"]
        assert s["size"]==(4657 if a=="gru"else 4627)
        assert len(steps[i,a])==1080 and steps[i,a]==steps[i,"delayed"]
        if a!="gru":assert s["start"]==fits[i,"delayed"]["start"]
    tables["items"]=list(rows("items"))
    tables["words"]=list(rows("words"))
    verified=set()
    for z in rows("tests"):
        seed,a=z["seed"],z["arm"]
        name=a if a in results.ARMS[:5]else "mixed"
        assert z["model"]==fits[seed,name]["receipt"]
        if z["verified"]:verified.add((seed,a))
    assert {(x["seed"],x["arm"])for x in tables["words"]}==verified
    for i in sorted(sources):results.decisions(tables,i)
    for table in ("panels","changes","opposites","decision","course"):
        assert tables[table]==list(rows(table))
    print("SECONDPOSTR",len(verified),"replayed comparisons",len(tables["words"]),"states")


if __name__=="__main__":test()
