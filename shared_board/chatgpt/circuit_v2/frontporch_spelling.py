"""FRONTPORCH. Recount spelling-channel changes without importing the model."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from frontporch_counts import check


def total():
    check()
    trials=buckets([v for v in rows("items","frontporch")if v["name"]in ("holder","place")],
                   "arm","name","fresh","seed")
    out=[]
    for arm in ("original","named","linked"):
        for f in range(2):
            for name,lex in (("holder","person"),("place","where")):
                for seed in (1,2,3):
                    w=trials[arm,name,f,seed]
                    base=trials["original",name,f,seed]
                    pairs=list(zip(base,w,strict=True))
                    assert len(pairs)==48 and all(v["message"]==r["message"]and v["j"]==r["j"]for v,r in pairs)
                    lost=[(v,r)for v,r in pairs if v["ok"]and not r["ok"]]
                    out.append(dict(seed=seed,arm=arm,invented=f,target=name,total=48,
                       in_memory=sum(v[lex]for v in w),delivered=sum(v["ok"]for v in w),
                       miss_with_word=sum(v[lex]and not v["ok"]for v in w),
                       untouched=sum(v["spelling"]==r["spelling"]for v,r in pairs),
                       fewer=sum(r["chars"]<v["chars"]for v,r in lost),
                       erased=sum(v["spelling"]!=r["spelling"]for v,r in lost),
                       loss=len(lost),repairs=sum(r["ok"]and not v["ok"]for v,r in pairs)))
    return out


if __name__=="__main__":
    result=total()
    if sys.argv[1:]==["save"]:
        from report import output
        output("frontporch_spelling_001.csv",result)
    assert result==list(rows("spelling","frontporch"))
    for k,g in buckets(result,"arm","invented").items():
        print(*k,*(sum(r[v]for r in g)for v in ("in_memory","delivered","loss","erased","fewer","repairs")))
