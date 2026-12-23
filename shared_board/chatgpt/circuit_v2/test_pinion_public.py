"""Recount every published contact bit, including missed releases."""
from pathlib import Path
from collections import Counter,defaultdict
import sys
import csv


def rows(k):
    return [r for p in sorted((Path(__file__).resolve().parent/"metrics").glob("pinion_"+k+"_*.csv"))
            for r in csv.DictReader(p.open(encoding="utf-8"))]


def check():
    fits=rows("fits")
    steps=rows("changes")
    terms=rows("panels")
    decisions=rows("decision")
    fields="reached late normal wrong unwanted held caught moved pairs".split()
    groups=defaultdict(list)
    identity=lambda r:(r["seed"],r["family"],r["arm"],r["condition"])
    for z in rows("blocks"):groups[identity(z)].append(z)
    assert fits and len(fits)==len({(r["seed"],r["family"])for r in fits})
    assert len(steps)==12*len(fits)and len(terms)==len(groups)==36*len(fits)
    assert len(set(map(identity,terms)))==len(terms)==len(decisions)*6
    verified=defaultdict(dict)
    matched={}
    for z in terms:
        k=identity(z)
        totals=Counter()
        blocks=groups[k]
        assert [int(r["start"])for r in blocks]==list(range(0,1024,64))
        for line in blocks:
            flags={v:int(line[v],16)for v in fields}
            assert all(len(line[v])==16 for v in flags)
            assert int(line["n"])==64 and float(line["peak"])<=6.0001
            assert flags["normal"]&~flags["reached"]==0 and flags["wrong"]&flags["normal"]==0
            assert flags["late"]&flags["reached"]==0 and not flags["caught"]
            assert flags["pairs"]==flags["normal"]&~flags["unwanted"]
            totals.update({v:n.bit_count()for v,n in flags.items()})
            if z["arm"]!="fixed":
                branch=z["arm"]in ("joint","placement","reverse")
                ix=(k[:2],z["condition"],line["start"],branch)
                a=tuple(line[v]for v in ("trace","reached","normal","late","held","wrong"))
                assert matched.setdefault(ix,a)==a
        assert int(z["n"])==1024 and all(int(z[v])==totals[v]for v in fields)
        ok=totals["normal"]>=1014 and totals["pairs"]>=1004 and not any(totals[v]for v in ("held","caught","late","unwanted"))
        assert int(z["mechanical"])==ok and int(z["original"])==(ok and not totals["moved"])
        verified[k[:3]][k[-1]]=z
    for z in decisions:
        rows0=verified[z["seed"],z["family"],z["arm"]]
        use=[rows0[k]for k in ("ordinary","slower","faster")]
        assert len(rows0)==6 and all(int(z[k])==all(int(t[k])for t in use)for k in ("mechanical","original"))
        for k,f in (("unwanted","unwanted"),("ordinary","normal"),("pairing","pairs")):
            assert int(z[k])==sum(int(t[f])for t in use)
    print("PINION",len(fits),"motors",len(terms),"comparisons",len(terms)*1024,"paired probes")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]and not sys.flags.optimize
    check()
