"""Recompute timing and donor comparisons without the writer or data root."""
from pathlib import Path
import csv
import sys


def read(kind):
    return [z for f in sorted((Path(__file__).resolve().parent/"metrics").glob("foreplan_"+kind+"_*.csv"))
            for z in csv.DictReader(f.open(encoding="utf8"))]


def actor(z):return z["actor"],int(z["seed"]),int(z["reader_match"])


def verify():
    panels,trials,paths,fits,decision=map(read,("panels","trials","paths","fits","decision"))
    n=len(fits)
    assert n>0 and len(trials)==576*n and len(paths)==48*n and len(panels)==12*n and len(decision)==2*n
    pairs={actor(f)for f in fits}
    assert len(pairs)==n and all({actor(z)for z in rows}==pairs for rows in (trials,panels,paths,decision))
    for key in pairs:
        choose=lambda g:[z for z in g if actor(z)==key]
        h=choose(fits)[0]
        assert int(h["width"])==192
        for f in ("common","novel"):
            batch={z["arm"]:z for z in choose(panels)if z["form"]==f}
            raw={(z["arm"],int(z["d"]),int(z["j"])):z for z in choose(trials)if z["form"]==f}
            branches={(z["arm"],int(z["d"])):z for z in choose(paths)if z["form"]==f}
            assert set(batch)=={"continuous","carry","brief","erase","exchange","role"}
            assert len(raw)==288 and len(branches)==24
            for a,r in batch.items():
                group=[raw[a,d,j]for j in range(0,24,2)for d in range(4)]
                for field in set(r)-{"actor","seed","reader_match","form","arm"}:
                    assert int(r[field])==sum(int(z[field])for z in group)
                for d in range(4):
                    path=branches[a,d]
                    anchor=branches["carry",d]
                    assert all(path[k]==anchor[k]for k in ("start","state","file","live","deposit","result"))
                    if a=="continuous":assert path["end"]==anchor["end"]and path["trace"]==anchor["trace"]
                    if a in ("exchange","role"):assert path["other"]==branches["carry",d^(1 if a=="exchange"else 2)]["deposit"]
                    assert int(path["live"])==sum(int(raw["carry",d,j]["pieces"])>24 for j in range(0,24,2))
                for z in group:
                    orig=raw["carry",int(z["d"]),int(z["j"])]
                    assert z["prefix4"]==orig["prefix4"]
                    if a!="brief":assert z["prefix24"]==orig["prefix24"]
                    assert int(z["complete"])==int(z["open"])*int(z["right"])
                    assert int(z["open"])==int(z["role"])*int(z["tool"])*int(z["signal"])*int(z["structure"])
                    assert (z["same"]=="1")==(int(z["first_difference"])<0)==(z["issued"]==orig["issued"])
                    assert (z["same_as_original"]=="1")== (z["issued"]==z["reference"])
                    if a in ("carry","continuous"):assert z["same"]=="1"
            p=next(z for z in choose(decision)if z["form"]==f)
            anchor=int(batch["carry"]["complete"])
            assert int(p["whole"])==anchor
            for a in ("brief","erase","exchange"):
                assert int(p[a])==anchor-int(batch[a]["complete"])
            delta=int(batch["exchange"]["rival_action"])-int(batch["carry"]["rival_action"])
            loss=sum(raw["carry",d,j]["tool"]>raw["role",d,j]["tool"]for d in range(4)for j in range(0,24,2))
            assert int(p["lost"])==loss and delta==int(p["donor"])
            ok=int(p["brief"])>=8 and int(p["erase"])>=6 and int(p["exchange"])>=8 and delta>=8 and loss<=3
            assert int(ok)==int(p["passed"])
    print("FOREPLAN",len(trials),"story records",n,"fits",sum(int(z["passed"])for z in decision),"passing panels")


if __name__=="__main__":
    assert not sys.flags.optimize and sys.argv[1:]==["--public"]
    verify()
