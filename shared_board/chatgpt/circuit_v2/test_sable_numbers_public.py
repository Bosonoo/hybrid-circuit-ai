"""Check response counts against the SABLE tape fingerprints and grading."""
from pathlib import Path
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_sable_public import load,g

FIELDS=tuple("zero one two three four five six seven eight nine ten eleven twelve blank digit phrase5 other limit".split())


def test():
    rows=load("numbers")
    receipts={(r["seed"],r["arm"],r["d"],r["part"]):r["source"]for r in load("proofs")if r["form"]=="later"}
    expected=Counter()
    cases=Counter()
    for z in load("later"):
        key=z["seed"],z["arm"],z["edit"]
        expected[key]+=z["aside"]
        cases[key]+=1
    hits=Counter()
    n=Counter()
    for z in rows:
        assert g.EDITS[z["d"]]==z["edit"]
        assert z["source"]==receipts.pop((z["seed"],z["arm"],z["d"],z["part"]))
        assert all(isinstance(z[j],int)and z[j]>=0 for j in FIELDS)
        m=sum(z[j]for j in FIELDS)
        assert m==(8 if z["part"]==2 else 12)
        key=z["seed"],z["arm"],z["edit"]
        hits[key]+=z["five"]
        n[key]+=m
    assert not receipts and n==cases and hits==expected and set(n.values())=={32}
    print("SABLE arithmetic aside",len(rows),"panels",sum(n.values()),"answers to one repeated question")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and sys.argv[1:]==["--public"]
    test()
