"""Recount every published contact bit, including missed releases."""
from pathlib import Path
from collections import Counter,defaultdict
import sys
import csv


def rows(k):
    return [r for p in sorted((Path(__file__).resolve().parent/"metrics").glob("pinionr_"+k+"_*.csv"))
            for r in csv.DictReader(p.open(encoding="utf-8"))]


def check():
    fits=rows("fits")
    steps=rows("changes")
    terms=rows("panels")
    decisions=rows("decision")
    fields="reached late normal wrong unwanted held caught moved pairs".split()
    groups=defaultdict(list)
    identity=lambda r:(r["seed"],r["panel"],r["family"],r["arm"],r["condition"])
    for z in rows("blocks"):groups[identity(z)].append(z)
    assert fits and len(fits)==len({(r["seed"],r["family"],r["panel"])for r in fits})
    assert len(steps)==(21*len(fits))//2 and len(terms)==len(groups)==36*len(fits)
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
            ix=(k[:3],z["condition"],line["start"])
            a=tuple(line[v]for v in ("trace","reached","late"))
            # Press tick may move, but the unaltered press level fixes the time.
            assert matched.setdefault(ix,(line["ticks"],a[-1]))==(line["ticks"],a[-1])
        assert int(z["n"])==1024 and all(int(z[v])==totals[v]for v in fields)
        ok=totals["normal"]>=1014 and totals["pairs"]>=1004 and not any(totals[v]for v in ("held","caught","late","unwanted"))
        assert int(z["mechanical"])==ok and int(z["original"])==(ok and not totals["moved"])
        verified[k[:4]][k[-1]]=z
    for z in decisions:
        rows0=verified[z["seed"],z["panel"],z["family"],z["arm"]]
        use=[rows0[k]for k in ("ordinary","slower","faster")]
        assert len(rows0)==6 and all(int(z[k])==all(int(t[k])for t in use)for k in ("mechanical","original"))
        assert int(z["durable"])==all(int(c["pairs"])>=1004 and not any(int(c[j])for j in ("unwanted","held","caught","late")) for c in rows0.values())
        if z["panel"]=="earlier"and z["arm"]=="prior":
            source=Path(__file__).resolve().parent/"metrics"/"pinion_panels_01.csv"
            for before in csv.DictReader(source.open(encoding="utf8")):
                if before["arm"]=="joint" and (before["seed"],before["family"])==(z["seed"],z["family"]):
                    now=rows0[before["condition"]]
                    assert all(before[k]==now[k]for k in before if k!="arm")
        for k,f in (("unwanted","unwanted"),("ordinary","normal"),("pairing","pairs")):
            assert int(z[k])==sum(int(t[f])for t in use)
    print("PINIONR",len(fits),"motors",len(terms),"comparisons",len(terms)*1024,"paired probes")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]and not sys.flags.optimize
    check()
