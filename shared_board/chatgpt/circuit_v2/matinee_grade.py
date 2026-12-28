"""MATINEE. Count pairs and delivery failures even when a trial had no text to grade."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from matinee_cases import SOURCES,deck,pin
from matinee_marks import RATINGS
from loom_counts import rows,buckets
from report import output

BITS=("binding","purpose","use","effect","coherent")


def grade(name):
    assert name in SOURCES
    src="matinee"+name
    packs={v["seed"]:v for v in rows("packs",src)}
    items=buckets(rows("items",src),"seed")
    controls={(v["seed"],v["arm"]):v for v in rows("runs",src)}
    bits=[];trials=[];totals=[];gates=[]
    for (part,i),(key,marks)in sorted(RATINGS.items()):
        if name!=part:continue
        z=packs[i]
        answers=marks.split()
        assert len(answers)==z["n"]and z["cards"]==key
        assert all(len(t)==5 and set(t)<={"0","1"}for t in answers)
        for k,s in enumerate(answers,1):
            bits.append(dict(seed=i,deck=key,card=k,**dict(zip(BITS,map(int,s),strict=True))))
        data=items[i,]
        assert z["items"]==pin([{k:v for k,v in r.items()if k!="card"}for r in data])
        assert len(data)==288 and {r["card"]for r in data if r["card"]}==set(range(1,z["n"]+1))
        for (arm,),b in buckets(data,"arm").items():
            assert pin([{k:v for k,v in r.items()if k!="card"}for r in b])==controls[i,arm]["items"]
            g=buckets(b,"panel")
            assert len(g)==3
            result={}
            for panel in ("exact","different"):
                here=[]
                for j,u in enumerate(g[panel,]):
                    assert u["j"]==j and u["prompt"]==pin(deck(i)[j])
                    s=answers[u["card"]-1]if u["card"]else "00000"
                    judge=int(s=="11111")
                    row=dict(seed=i,arm=arm,panel=panel,j=j,swap=u["swap"],card=u["card"],
                        **dict(zip(BITS,map(int,s),strict=True)),literal=u["full"],copy=u["exact"],
                        credible=judge,complete=u["eligible"]*judge,eligible=u["eligible"])
                    trials.append(row)
                    here.append(row)
                result[panel]=[r["complete"]for r in here]
                for section in ("all","straight","crossed"):
                    v=[r for r in here if section=="all"or r["swap"]==int(section=="crossed")]
                    totals.append(dict(seed=i,arm=arm,panel=panel,section=section,n=len(v),
                         **{k:sum(t[k]for t in v)for k in (*BITS,"credible","complete","literal","copy","eligible")}))
            x,y=result["exact"],result["different"]
            pairs=sum(s*t for s,t in zip(x[::2],x[1::2],strict=True))
            spoiled=sum(s>t for s,t in zip(x,y,strict=True))
            repaired=sum(s<t for s,t in zip(x,y,strict=True))
            excess=sum(u["excess"]for u in b)
            invalid=sum(u["invalid"]for u in b)
            assert len(x)==len(y)==len(g["cancel",])==48
            gates.append(dict(seed=i,arm=arm,practice=sum(x),pairs=pairs,changed=sum(y),
                repaired=repaired,spoiled=spoiled,excess=excess,invalid=invalid,
                quiet=sum(u["quiet"]for u in g["cancel",]),under=int(sum(x)<24),
                reword=int(spoiled-repaired>=12),strong=int(sum(x)>=36 and pairs>=16 and not(excess or invalid))))
    assert gates
    return dict(marks=bits,judgments=trials,reading=totals,gate=gates)


if __name__=="__main__":
    name=sys.argv[1]
    scores=grade(name)
    for section,records in scores.items():
        for j in range(0,len(records),384):output(f"matinee{name}_{section}_{j//384+1:03d}.csv",records[j:j+384])
        assert list(rows(section,"matinee"+name))==records
    for v in scores["gate"]:print("MATINEE",name,v)
