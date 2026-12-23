"""Recount SABLE's independent questions and compare its interrupted answers."""
from pathlib import Path
from collections import defaultdict
import sys,csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_sable_public import ROOT,integer,load,g
from sumtable_totals import examine


def read(name):
    rows=[]
    for j,p in enumerate(sorted(ROOT.glob("sumtable_"+name+"_??.csv")),1):
        assert p.name.endswith("_%02d.csv"%j)
        with p.open("r",encoding="utf8",newline="")as f:
            block=[{k:integer(v)for k,v in z.items()}for z in csv.DictReader(f)]
        assert 0<len(block)<=500
        rows.extend(block)
    return rows


def test():
    assert sys.flags.isolated and not sys.flags.optimize
    rows=defaultdict(list)
    rows["answers"]=read("answers")
    ref=load("later")
    seen=set()
    same={}
    held=[]
    for z in read("studies"):
        i,a=z["seed"],z["arm"]
        assert i in (1,2,3)and a in g.ARMS and (i,a)not in seen
        seen.add((i,a))
        for key in ("exam","replay","inputs","parent","methods","course","author","proof","wires"):
            assert len(z[key])==64 and set(z[key])<=set("0123456789abcdef")
        assert z["ticks"]>0
        pins=z["course"],z["wires"],z["inputs"],z["parent"]
        assert same.setdefault(i,pins)==pins
        held.append(z["inputs"])
        examine(rows,i,a,ref)
    assert len(set(held))<=1
    assert len(rows["answers"])==len(seen)*216
    for key in ("decision","forms","pairs","matched"):
        assert rows[key]==read(key),key
    print("SUMTABLE",len(seen),"fits",len(rows["answers"]),"questions",sum(v["ready"]for v in rows["decision"]),"passes")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    test()
