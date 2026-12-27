"""Recount the repetition screen from anonymous story and pair counts."""
from pathlib import Path
import sys,csv,re
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import outpour as x


def load(k):
    tables=defaultdict(list)
    for p in sorted((x.report.HERE/"metrics").glob(f"outpour_{k}_???.csv")):
        with p.open(encoding="utf-8-sig",newline="")as f:
            for v in csv.DictReader(f):
                ids=tuple(v.pop(t) for t in ("study","seed","arm"))
                assert ids[0]in x.GROUPS and ids[1]in "123"and re.fullmatch("[a-z0-9_]+",ids[2])
                if k=="sources":
                    assert all(re.fullmatch("[0-9a-f]{64}",a) for a in v.values())
                    assert v["reader"]==x.b.sha(Path(x.__file__))
                else:v={key:int(val)for key,val in v.items()}
                tables[ids].append(v)
    return tables


def main():
    assert x.measure("A leaf fell.",1)["flag"]==0
    assert x.measure("",1)["common"]==0
    assert x.measure("a "*299,0)["flag"]==0
    row=x.measure("a "*300,0)
    assert row["longest"]==row["common"]==300 and row["flag"]==row["dominant"]==row["letters"]==row["flat"]==1
    assert x.measure("red blue green "*100,1)["flat"]
    summary,items,pairs,sources=[load(k)for k in ("summary","items","pairs","sources")]
    assert summary and set(summary)==set(items)==set(pairs)==set(sources)
    for k in summary:
        assert len(sources[k])==1
        assert [(r.pop("swap"),r.pop("j"))for r in items[k]]==[divmod(n,12)for n in range(24)]
        for r in items[k]:
            assert 0<=r["longest"]<=r["common"]<=r["words"]
            assert 0<=r["distinct_six"]<=r["grams"]
            assert 0<=r["unique_lines"]<=r["lines"]
            assert all(r[f]==v for f,v in x.flags(r).items())
        assert [r.pop("j")for r in pairs[k]]==list(range(12))
        for j,r in enumerate(pairs[k]):
            short=min(items[k][j]["words"],items[k][j+12]["words"])
            assert r["grams"]==max(0,short-7) and 0<=r["hit"]<=r["grams"]
        assert summary[k]==[x.reduce(items[k],pairs[k])]
    print("OUTPOUR",len(summary),"recounts",len(summary)*24,"paired-story outputs")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    main()
