"""Recheck CASTON grouping without weights, the original tokenizer or Torch."""
import csv
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import caston_counts as c


def check():
    c.verify()
    with c.path("items").open(encoding="ascii",newline="")as f:
        rows={(r["draw"],r["people"],r["change"],int(r["j"])):r for r in csv.DictReader(f)}
    assert len(rows)==3072
    with c.path("summary").open(encoding="ascii",newline="")as f:
        for s in csv.DictReader(f):
            key=(s["draw"],s["people"],s["change"])
            a=s["rule"]
            count=Counter()
            for j in range(128):
                r=rows[(*key,j)]
                good=lambda m:all(int(r[m]) & (1<<b)for b in (0,1,2))
                condition=good("before") and good(a)
                reference=good("before") and good("add")
                count["paired"]+=condition
                count["repairs"]+=condition and not reference
                count["spoils"]+=reference and not condition
                count["damaged"]+=bool(int(r["before"])&4)and not (int(r[a])&4)
                count["stale"]+=int(r[a+"_stale"])
                if s["change"]=="move":
                    partner=rows[s["draw"],s["people"],"transfer",j]
                    assert partner["before"]==r["before"]
                assert r["blank"]=="0"
                if a=="hold":
                    assert int(r[a])&4==int(r["before"])&4
                    assert not condition
            assert all(int(s[k])==v for k,v in count.items())
    assert not c.pairs({"before":15,"residual":11},"residual")  # lost unaffected item
    assert not c.pairs({"before":13,"residual":15},"residual")  # wrong hypothetical
    assert c.pairs({"before":7,"residual":7},"residual")       # direct probe separate
    print("All paired counts and status flips agree")


if __name__=="__main__":
    assert not sys.flags.optimize
    check()
