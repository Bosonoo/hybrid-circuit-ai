"""Compare the offline masked reading with each frozen REED/PLAYHOUSE visit."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from playhouse_delivered import cards,rows,c,worlds,STUDIES
from studio_records import output,buckets
from playhouse_delivery_marks import marks
CODE="playhousereview"


def total(refs):
    signature,ratings=marks(1)
    source={}
    totals=[]
    judgments=[]
    for arm in STUDIES:
        name="playhousedesk"if arm=="linked"else"reed"
        archive=buckets((q for q in rows("items",name)if q["arm"]==arm),"seed","j")
        visits=buckets((q for q in rows("visits",name)if q["arm"]==arm),"seed","j")
        for i in (1,2,3):
            cases=[]
            for j in range(12,16):
                ref,=[q for q in refs if q["arm"]==arm and q["seed"]==i and q["j"]==j]
                v,=visits[i,j]
                logs=archive[i,j]
                record=[g for g in logs if g["name"]=="story"]
                assert len(record)<=1
                if record:
                    x,=record
                    assert x["observed"]==ref["trace"]and ref["words"]<=x["chars"]
                    if not x["submit"]:assert not ref["words"]
                else:
                    assert ref["trace"]==c.pin(None)and not ref["words"]
                t=ref["ticket"]
                assert 1<=t<=len(ratings)and len(ref["item"])==64
                assert source.setdefault(t,ref["item"])==ref["item"]
                grade=ratings[t-1]
                ok=int(all(grade[k]for k in ("need","use","applies","resolves","clear")))
                assert not ok or ref["words"]
                automatic=record[0]["right"]if record else 0
                cases.append(dict(**ref,**grade,review=ok,automatic=automatic,agreed=ok*automatic,
                            complete=v["complete"],joint=ok*v["complete"],scorecard=signature))
            judgments.extend(cases)
            plain=sum(visits[i,j][0]["complete"]for j in range(12))
            sums={k:sum(g[k]for g in cases)for k in ("review","automatic","agreed","complete","joint")}
            pairs=sum(cases[k]["joint"]*cases[k+1]["joint"]for k in (0,2))
            totals.append(dict(seed=i,arm=arm,**sums,plain=plain,together=plain+sums["joint"],pairs=pairs))
    assert len(source)==len(set(source.values()))==len(ratings)
    assert len(judgments)==len(refs)==48
    return judgments,totals


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if len(sys.argv)==2:
        view,items=cards(Path(sys.argv[1]))
        assert c.pin(view)==marks(1)[0]
        output(CODE+"_receipts_001.csv",items)
        for tag,q in zip(("items","summary"),total(items),strict=True):
            output(CODE+"_"+tag+"_001.csv",q)
    a,b=total(list(rows("receipts",CODE)))
    assert a==list(rows("items",CODE))and b==list(rows("summary",CODE))
    for r in b:
        if r["arm"]=="linked":print("PLAYHOUSE",r)
