"""CONCOURSE. The legacy tests plus three blocks of SETTYPE recombinations."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import streetcar_cases as old
from streetcar_cases import pin
from endcap_cases import histories

FRESH=("fresh0","fresh1","fresh2")
SETS=old.SETS[:1]+FRESH+old.SETS[1:]
PANELS=("earlier","fresh","split","return","cancel")


def cases(i,s):
    assert s in SETS
    if s in FRESH:
        j=16*FRESH.index(s)
        return histories(i,"fresh")[j:j+16]
    return old.cases(i,s)


def check(i):
    b={k:cases(i,k)for k in SETS}
    assert pin({q:b[q]for q in old.SETS})==old.check(i)
    t=sum([b[q]for q in FRESH],[])
    assert t==histories(i,"fresh")and len(t)==48 and all(x["index"]==j for j,x in enumerate(t))
    assert sum(len(w)for w in b.values())==147
    return pin(b)


def section(k):
    return k[:-1]if k[-1].isdigit()else k


if __name__=="__main__":
    for seed in (1,2,3):print(seed,check(seed))
