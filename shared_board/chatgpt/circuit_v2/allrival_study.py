"""Packing test for the ALLRIVAL fixed dictionaries. Exact CPU replay."""
from fractions import Fraction as F
from pathlib import Path
import argparse
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import allrival as ar
from sourcehull_study import read,unpack,csv_file,setup


def cases():
    raw = read("wordcover_dictionary")
    known = read("wordcover_prices")
    assert len(raw)==len(known)==144
    for i,(r,k) in enumerate(zip(raw,known,strict=True)):
        assert (int(r["pair"]),int(r["role"]))==divmod(i,3)
        assert (r["pair"],r["role"])==(k["pair"],k["role"])
        words = tuple(unpack(r["codes"]))
        chosen = tuple(w for w in words if all(w))
        assert len(chosen)==int(k["clean"])
        L = len(words[0])
        assert 4<=L<=6 and L==int(k["varying"])==int(k["length"])
        yield i,L,chosen


def row(i,L,chosen):
    mu = F(1,16)
    size = min(32,L,len(chosen))
    md = dict(pair=i//3,role=i%3,length=L,words=len(chosen),cap=size)
    if not chosen:
        return dict(**md,packing=0,marks="none",t="na",u="na",lower="na",upper="na",closed="na")
    marks = ar.pack(chosen)
    assert marks==ar.slower(chosen)
    s = len(marks)
    assert 1<=s<=size
    t,u = ar.high(s,mu)
    cols = ar.disjoint(chosen,26,marks,t,32)
    lo = ar.certify(chosen,26,cols,t,u)
    hi = ar.score(*ar.high(size,mu))
    assert lo<=hi and (s==size)==(lo==hi)
    return dict(**md,packing=s,marks="p"+".".join(f"{k}r{v}" for k,v in marks),
                t=t,u=u,lower=lo,upper=hi,closed=int(s==size))


def digest(records):
    c = [p for p in records if p["words"]]
    assert len(c)==138 and len(records)==144
    sharp = sum(p["closed"] for p in c)
    return dict(total=len(records),eligible=len(c),single=sum(p["words"]==1 for p in c),
                many=sum(p["words"]>1 for p in c),exact=sharp,
                exact_positive=sum(p["closed"] and p["lower"]>0 for p in c),
                lower_positive=sum(p["lower"]>0 for p in c),
                maximum=max(p["lower"] for p in c),max_upper=max(p["upper"] for p in c),
                gate=int(sharp>=100))


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser()
    dev = cli.add_mutually_exclusive_group()
    dev.add_argument("--reverse",action="store_true")
    dev.add_argument("--write",action="store_true")
    args = cli.parse_args()
    setup()
    start = time.monotonic()
    items = list(cases())
    body = []
    for i,L,w in (items[::-1] if args.reverse else items):
        assert time.monotonic()-start<900
        body.append(row(i,L,w[::-1] if args.reverse else w))
    body.sort(key=lambda p:(p["pair"],p["role"]))
    result = digest(body)
    print(result)
    if args.write:
        assert shutil.disk_usage(HERE).free>(17*1024+100)*2**20
    for label,rows in (("packing",body),("summary",[result])):
        csv_file(rows,HERE/("metrics/allrival_"+label+"_001.csv"),args.write)
    print("elapsed",round(time.monotonic()-start,3))


if __name__=="__main__":
    main()
