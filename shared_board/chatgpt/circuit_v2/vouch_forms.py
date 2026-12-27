"""VOUCH. Exploratory breakdown of the original wording panel by defining phrase."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from byname_cases import phrase,FRESH
from vouch_cases import pin,case


def forms():
    table=[]
    for r in rows("items","vouch"):
        if r["panel"]!="wording":continue
        d,j=r["dataset"],r["j"]
        q=case(d,"wording",j)
        other=case(d,"meaning",j)
        assert pin(q)==r["target"] and q["first"]==other["first"]==2
        assert q["lines"][2:]==other["lines"][2:]
        form,=[k for k,f in enumerate(FRESH)if phrase(f,(q["label"],q["roles"][0][0]))in q["lines"][1]]
        words=FRESH[form].removesuffix(".").split()
        table.append(dict(r,form=form,offset=words.index("#")-words.index("~")))
    result=[]
    for (i,k,lag),rr in sorted(buckets(table,"seed","form","offset").items()):
        result.append(dict(seed=i,form=k,offset=lag,n=len(rr),
              **{n:sum(z[n]for z in rr)for n in ("oracle","competition","chain")},
              directed=sum(z["slot"]==z["focus"]for z in rr)))
    return result


if __name__=="__main__":
    result=forms()
    assert len(result)==12 and sum(x["n"]for x in result)==576
    if sys.argv[1:]==["--record"]:
        from report import output
        output("vouch_forms_001.csv",result)
    assert result==list(rows("forms","vouch"))
    for r in result:print("VOUCH",*r.values())
