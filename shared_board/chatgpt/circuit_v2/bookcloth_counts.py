"""BOOKCLOTH. Verify the contact gate separately from any free writes."""
from pathlib import Path
import sys,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import buckets,rows
from bookcloth_cases import ARMS,MODES,PROBES,BRANCH,deck,check,pin
STUDY="bookcloth"
PIN="f68f0bf061770a0cf21dfaa0867316280715798439b53debeda67620874392cf"
FIELDS=("item","owner","place","all3","borrow","rival","over","strong","faint")


def collect(runs,log):
    cases=deck()
    check(cases)
    assert pin(cases)==PIN
    fits=buckets(runs,"seed","arm")
    assert set(fits)==set(itertools.product((1,2,3),ARMS))
    blocks=buckets(log,"seed","arm")
    assert fits.keys()==blocks.keys()
    tab=[]
    verdict=[]
    for (i,a),b in fits.items():
        r,=b
        items=blocks[i,a]
        assert r["units"]==pin(items)and r["course"]==PIN
        by=buckets(items,"branch","mode")
        assert set(by)==set(itertools.product(BRANCH,PROBES))
        for name in BRANCH:
            for mode in PROBES:
                v=by[name,mode]
                old=by[name,"base"]
                assert [p["j"]for p in v]==list(range(48))
                for j,t in enumerate(v):
                    assert t["line"]==pin(cases[j][1][BRANCH.index(name)])
                    assert t["all3"]==t["item"]*t["owner"]*t["place"]and t["all3"]+t["rival"]<=1
                    ref=by[name,"both"]
                    assert t["original"]==old[j]["original"]and t["deposit"]==old[j]["deposit"]
                    assert t["from_subject"]==ref[j^int(mode=="donor")]["from_subject"]
                    if mode in MODES or mode=="sham":
                        assert t["hold"]==old[j]["hold"]and t["ppm"]==old[j]["ppm"]
                    if mode=="sham":assert t["signal"]==ref[j]["signal"]
                gain=sum(y["all3"]>x["all3"]for x,y in zip(old,v))
                loss=sum(y["all3"]<x["all3"]for x,y in zip(old,v))
                tab.append(dict(seed=i,arm=a,branch=name,mode=mode,
                    **{k:sum(x[k]for x in v)for k in FIELDS},repaired=gain,spoiled=loss,net=gain-loss))
        verdict.append(next(q["net"]for q in tab if q["branch"]=="story"and q["mode"]=="both"
                            and q["seed"]==i and q["arm"]==a)if a=="rc"else -99)
    return dict(packet=tab,entry=[dict(starts=sum(v>=24 for v in verdict),admit=int(sum(v>=24 for v in verdict)>=2))])


def verify():
    data=collect(list(rows("fits",STUDY)),list(rows("sites",STUDY)))
    for k,v in data.items():assert v==list(rows(k,STUDY))
    print("BOOKCLOTH",data["entry"])


if __name__=="__main__":verify()
