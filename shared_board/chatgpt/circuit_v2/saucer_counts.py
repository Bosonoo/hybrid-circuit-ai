"""Compare the same synthetic questions after more story practice. No reference transcript."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from teatime_counts import distinct,combine,contrast,rows,buckets,pin,deck,audit,outcome
from saucer_mask import ARMS

RAW=("models","visits","lines")
STUDY="saucer"
PAIRS=(("early","direct"),("raw_early","raw_later"),("early","raw_early"),("direct","raw_later"))


def compare(x,y):
    assert len(x)==len(y)==96
    groups=contrast(x,y)
    ok=groups["active"]
    orig,actual=map(combine,(x,y))
    earlier=actual["complete"]>=orig["complete"]
    risk=any(v["ok"]>w["ok"]for v,w in zip(x,y,strict=True)if v["role"]=="quiet")
    agree=sum(v["decision"]==w["decision"] for v,w in zip(x,y,strict=True)if distinct(v["j"],v["k"]))
    score=ok["repaired"]-ok["spoiled"]
    assert score==actual["both"]-orig["both"]
    return dict(earlier=orig["both"],later=actual["both"],net=score,repairs=ok["repaired"],
            spoils=ok["spoiled"],risk=int(risk),same_order=agree,kept=int(earlier),
            threshold=int(score>=8 and ok["spoiled"]<=3 and not risk and earlier)),groups


def total(models,visits,lines):
    assert models and [m["seed"]for m in models]==sorted({m["seed"]for m in models})
    assert len(visits)==48*len(models) and len(lines)==6*len(visits)
    old=buckets(rows("lines","teatime"),"seed","arm")
    logs=buckets(lines,"seed","arm")
    results=buckets(visits,"seed","arm")
    scores,changes,contrasts=[],[],[]
    for m in models:
        i=m["seed"]
        assert m["deck"]==audit()and m["early"]!=m["later"]
        assert m["lines"]==pin([l for l in lines if l["seed"]==i])
        assert m["visits"]==pin([r for r in visits if r["seed"]==i])
        live={a:logs[i,a]for a in ARMS}
        live["direct"]=old[i,"direct"]
        assert len(live["direct"])==96
        labels={}
        for a in ARMS:
            rr=live[a]
            items=results[i,a]
            assert [v["j"]for v in items]==list(range(16))and len(rr)==96
            for j,v in enumerate(items):
                block=rr[6*j:6*j+6]
                assert v["exam"]==v["repeat"]and v["logs"]==pin(block)and len(v["saved"])==64
                for k,line in enumerate(block):
                    assert (line["j"],line["k"],line["cue"])==(j,k,pin(deck()[j][k]))
                    assert line["role"]==live["direct"][j*6+k]["role"]
                    assert line["before"]==(block[k-1]["state"]if k else "none")
                    assert outcome(line)==line["ok"]
                    if not distinct(j,k):assert dict(line,j=j-1)==rr[(j-1)*6+k]
                    if line["rank"]:
                        val=line["card"],line["natural"],line["useful"]
                        assert labels.setdefault(line["rank"],val)==val
                assert v["whole"]==int(all(l["ok"]for l in block))
        later=sorted(n for n in labels if n>m["original"])
        assert later==list(range(m["original"]+1,m["original"]+m["cards"]+1))
        assert pin([str(labels[k][1])+str(labels[k][2])for k in later])==m["marks"]
        for a in ("early","direct","raw_early","raw_later"):
            scores.append(dict(seed=i,arm=a,**combine(live[a])))
        for a,b in PAIRS:
            v,g=compare(live[a],live[b])
            changes.append(dict(seed=i,reference=a,candidate=b,**v,advance=int(b=="direct"and v["threshold"])))
            for role,out in g.items():contrasts.append(dict(seed=i,reference=a,candidate=b,role=role,**out))
    return dict(scores=scores,changes=changes,contrasts=contrasts)


def verify():
    t=total(**{k:list(rows(k,STUDY))for k in RAW})
    for k,v in t.items():assert list(rows(k,STUDY))==v,k
    for v in t["changes"]:print("SAUCER",*v.values())


if __name__=="__main__":verify()
