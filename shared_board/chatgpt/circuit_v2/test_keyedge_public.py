"""Audit only the observed offsets, transitions and attempted versus visible effects."""
from pathlib import Path
import csv
import sys
import math

def read(k):
    p=Path(__file__).resolve().parent/"metrics"/("keyedge_"+k+".csv")
    return list(csv.DictReader(p.open(encoding="utf8")))


def key(z):
    return z["actor"],int(z["seed"]),int(z["case"])


def check():
    sites=read("contacts")
    moves=read("releases")
    table={(key(m),m["arm"],int(m["unblocked"])):m for m in moves}
    assert sites and len(sites)==len(set(map(key,sites))) and len(sites)%4==0
    assert len(moves)==len(table)==16*sum(int(r["pressed"]) for r in sites)
    free=0
    for z in sites:
        k=key(z)
        assert k[2]in range(12,16)and len(z["archive"])==len(z["other"])==64
        if not int(z["pressed"]):
            assert not int(z["grid"])and not any(i==k for i,_,_ in table)
            continue
        x,y=float(z["ox"]),float(z["oy"])
        gap=12-max(abs(x),abs(y))
        assert 0<=gap<=12 and abs(float(z["barrier"])-gap)<1e-7
        assert int(z["grid"])==625 and int(z["escape"])==625-13**2
        assert int(z["reachable"])==int(gap<6)
        free+=int(gap<6)
        for d in (0,1):
            for mode in ("quiet","east","west","north","south","disabled","stop","go"):
                r=table[k,mode,d]
                u,v,p=[float(r[f])for f in ("dx","dy","pressure")]
                assert math.hypot(u,v)<=6.0001 and 0<=p<=1
                hit=int(p<=.35 and mode!="disabled"and max(abs(x+u),abs(y+v))<=12)
                assert int(r["button"])==int(p>.35) and int(r["edge"])==-int(p<=.35)
                assert int(r["downs"])==0 and int(r["attempt"])==int(r["typed"])==hit
                assert int(r["visible"])+int(r["dropped"])==hit and not int(r["waiting"])
                if d:assert not int(r["dropped"])
                if mode=="quiet":assert hit==1
                if mode=="disabled":assert hit==0
                if mode=="stop"and z["active"]=="0"and not d:
                    assert int(z["delivered"])==int(r["visible"])
    print("KEYEDGE",len(sites),"pairs",len(moves),"release controls",free,"with an exit")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]and not sys.flags.optimize
    check()
