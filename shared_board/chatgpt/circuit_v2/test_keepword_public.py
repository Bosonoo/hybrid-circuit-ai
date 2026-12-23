"""Run from a public copy beside the DAMPER and COUNTERPHRASE results."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import sys,csv,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import keepword_totals as m
from test_damper_public import TABLE,value


def read(stem):
    rows=[]
    for j,p in enumerate(sorted(TABLE.glob("keepword_"+stem+"_??.csv")),1):
        assert p.name.endswith("_%02d.csv"%j)
        with p.open("r",encoding="utf8",newline="")as f:
            batch=[{k:value(v)for k,v in row.items()}for row in csv.DictReader(f)]
        assert 0<len(batch)<=400
        rows.extend(batch)
    return rows


def test():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("studies","scenes","coded","fits","updates"):t[k]=read(k)
    r=m.references()
    seen=set()
    for z in t["studies"]:
        i=z["seed"]
        assert i in (1,2,3) and i not in seen
        seen.add(i)
        assert z["params"]==137507 and z["steps"]==512 and z["batch"]==64
        assert z["alpha"]==.5 and z["temperature"]==1 and z["rate"]==.0015
        assert z["revised"]!=z["practice"]and z["unique"]<=16384
        fits=[x for x in t["fits"]if x["seed"]==i]
        by={(a["kind"],a["arm"]):a for a in fits}
        assert len(fits)==12 and set(by)==set(product(m.KINDS,m.ARMS))
        assert len({x["sample"]for x in fits})==1
        for k in m.KINDS:
            assert len({by[k,a]["teacher"]for a in m.ARMS})==1
        for a,b in (("plain","retain"),("paired","both")):
            for key in ("pieces","inputs","targets","pad"):
                assert len({by[k,arm][key]for k,arm in product(m.KINDS,(a,b))})==1
        for (k,a),f in by.items():
            assert f["trained"]!=f["start"]and f["pieces"]>0
            steps=[u for u in t["updates"]if (u["seed"],u["kind"],u["arm"])==(i,k,a)]
            assert [u["step"]for u in steps]==list(range(1,513))
            assert all(math.isfinite(u[q])for u in steps for q in ("loss","kl","norm"))
        m.audit(t,i,r)
    for n in ("orders","groups","transfer","retention","decisions","contrasts"):
        assert t[n]==read(n),n
    assert len(t["updates"])==len(seen)*12*512 and len(t["scenes"])==256*len(seen)
    assert len(t["coded"])==sum((n+127)//128 for n in m.SIZES.values())*len(seen)
    print("KEEPWORD",len(seen),"seeds",len(t["fits"]),"fits",sum(z["passed"]for z in t["decisions"]),"passes")


if __name__=="__main__":
    assert sys.flags.isolated and sys.argv[1:]==["--public"]
    test()
