"""Check WAYGLASS publicly from compressed predictions alone."""
from pathlib import Path
import sys,csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wayglass_scores as s

def table(name):
    for f in sorted((s.HERE/"metrics").glob("wayglass_"+name+"_???.csv")):
        with f.open(encoding="utf8")as h:yield from csv.DictReader(h)


def typed(name,fields):
    rows=list(table(name))
    for r in rows:
        for k in fields.split():r[k]=int(r[k])
    return rows


def check():
    fits=typed("fits","seed n reserved values")
    series=typed("series","seed step practice monitor floor")
    assert fits and len(series)==len(fits)*1281
    assert len(fits)==len({(r["family"],r["seed"],r["arm"])for r in fits})
    older={(int(r["seed"]),r["arm"]):r for r in s.existing("fits")}
    for z in series:z["peak"]=float(z["peak"])
    for r in fits:
        c=older[r["seed"],r["family"]]
        assert r["original"]==c["first"]and r["prior"]==c["again"]
        assert int(c["parameters"])+736*(r["arm"]=="split")==r["n"]
        assert r["values"]==int(c["states"])
        rows=[row for row in series if all(r[k]==row[k]for k in ("seed","family","arm"))]
        if r["arm"]=="split":
            original=next(x for x in s.existing("series")if x["arm"]==r["family"]and int(x["seed"])==r["seed"]and int(x["step"])==0)
            assert r["base"]==original["practice_trace"]==rows[0]["practice_trace"]
    rebuilt=list(s.recount(series,fits))
    assert [{k:str(v)for k,v in r.items()}for r in rebuilt]==list(table("results"))
    assert [{k:str(v)for k,v in r.items()}for r in s.decide(rebuilt)]==list(table("decisions"))
    print("WAYGLASS",len(fits),[(z["seed"],z["family"],z["arm"],z["reserved"],z["delayed"])for z in rebuilt])


if __name__=="__main__":check()
