"""Recompute the two minimum coefficients including the public display.

Also evaluate extremal repeated pairs without enumerating multisets. No fits.
"""
from fractions import Fraction as F
from pathlib import Path
import csv
import math
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import smoothwire as protocol


def optimum(k,n):
    assert k>=0 and n>=2
    p = F(1,8**(2**(k//2)-1))
    if k==1 and n>2:
        return p,F(1,2)
    if k%2:
        return p,p*p
    return p,2*p


def attain(k,n):
    assert n>=2 and k>=0
    pair=(1,2) if k==1 and n>2 else (0,1)
    flag=(1 << (k+1))-2
    words=tuple(int(i==0)+int(i in pair)*flag for i in range(n))
    target=int(k%2) if 0 in pair else 0
    assert protocol.holder(words,k)==target
    y,d,p,b=protocol.score(words,k)
    left=min(v if i==target else -v for i,v in enumerate(y))
    gap=p[target]-max(x for i,x in enumerate(p) if i!=target)
    assert (F(left,d),F(gap,b))==optimum(k,n)


def display():
    with (ROOT/"metrics"/"pairwire_smooth_scale_001.csv").open("r",encoding="ascii") as f:
        rows=[{k:int(v) for k,v in r.items()} for r in csv.DictReader(f)]
    assert [r["k"] for r in rows]==list(range(1,7))
    body=(ROOT/"SMOOTHWIRE.md").read_text(encoding="utf8").splitlines()
    printed=[s[1:-1].replace(",","").split("|") for s in body if s[:1]=="|" and s[1].isdigit()]
    for row,seen in zip(rows,printed,strict=True):
        k,n=row["k"],row["n"]
        assert list(map(int,seen[:5]))==[row[x] for x in ("k","types","records","n","placements")]
        assert row["placements"]==n*math.comb(n,2)**k
        assert (row["sign_power"],row["rank_power"])==((k+1)//2,k//2)
        pair=F(row["sign_min"],row["sign_scale"]),F(row["rank_min"],row["rank_scale"])
        assert optimum(k,n)==pair, k
        if tuple(map(F,seen[5:]))!=pair:
            print("Display discrepancy",k,seen[5:],tuple(map(str,pair)))
            yield k


def run():
    if not __debug__:
        raise RuntimeError("Use assertions")
    for n in (2,3,6,7,12,15):
        for k in range(26):
            attain(k,n)
    print("156 checks with explicit scores")
    assert not list(display())
    print("Six displayed rows match exact counts and both normalized coefficients")


if __name__=="__main__":
    run()
