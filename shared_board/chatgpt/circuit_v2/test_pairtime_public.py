"""PAIRTIME. Public replay and independent tests of exchange and cost."""
from pathlib import Path
import sys
import csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pairtime_scores as p


def sanity():
    a=dict(d=1,ok=1,mask=1,gold=1,kind="job")
    b=dict(d=3,ok=1,mask=4,gold=1,kind="job")
    c=dict(a,ok=0,mask=4)
    d=dict(b,ok=0,mask=1)
    plus=p.swap([(a,b)])
    minus=p.swap([(c,d)])
    assert plus["repair"]==minus["spoil"]==2
    assert plus["both"]==minus["exchange"]==1
    assert plus["total"]==minus["total"]==4
    assert all(x["all_at"]==1 for x in list(p.caps([a,b]))[::2][:2])
    assert p.fixed([a,b])["most"]==1
    assert p.fixed([a,dict(b,kind="tool")])["most"]==2
    assert list(p.caps([c,d]))[0]["spoil"]==1
    z={(0,w,"job",r):dict(gold=(w^(w//2 if r else 0))%2)for w in range(8)for r in range(2)}
    assert sum(x["gold"]!=y["gold"]for x,y in p.pair(z,0))==4
    assert sum(x["gold"]!=y["gold"]for x,y in p.pair(z,1))==0
    assert all((p.at(dict(mask=m),d)==int(format(m,"08b")[-d]))for m in range(256)for d in range(1,9))


def test():
    assert not sys.flags.optimize
    sanity()
    data=p.read()
    for k,v in data.items():
        with (Path(__file__).parent/"metrics"/("pairtime_"+k+".csv")).open(encoding="utf-8-sig",newline="")as f:
            assert list(csv.DictReader(f))==[{j:str(x)for j,x in r.items()}for r in v]
    totals={(z["seed"],z["panel"]):z for z in p.rows("panels")if z["panel"]in p.FULL and z["arm"]=="timed"}
    for row in data["exchange"]:
        if row["kind"]!="all":continue
        b=totals[row["seed"],row["panel"]]
        assert (b["calls"],b["right"])==(row["total"],row["correct"])
        if row["matched"]:assert row["same"]==576
        else:assert row["same"]==288 and row["both"]==b["pairs"]
    assert len(data["decision"])==len(totals)>0
    for row in data["decision"]:
        assert row["used"]<=row["total"]
        assert row["used"]==384*(row["job"]+row["tool"]+row["effect"])
    print("PAIRTIME",len(totals),"panels checked")


if __name__=="__main__":test()
