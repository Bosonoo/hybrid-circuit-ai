"""Recount direction, timing, retention and swap scores from the public choices."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordmarkr_cases as c
import wordmark_totals as prev


def full(x,j,group,mode):
    assert len(x)==112
    return prev.t.recover(dict(j=j,choices=x[:-49],ties=x[-49:],mode=mode),group)


def assemble(table,i):
    deck=c.decks()
    rows=[r for r in table["records"]if r["seed"]==i]
    index={(z["mode"],z["panel"],z["j"]):z for z in rows}
    assert len(rows)==len(index)==24*len(c.ALL)*len(c.ARMS)
    stored={}
    counts={}
    for a in c.ARMS:
        for p in c.ALL:
            op=("ordinary","transfer","donor")if p in c.OTHER and a!="gru"else ("ordinary",)
            pred={k:[]for k in op}
            for j,group in enumerate(deck[p]):
                record=index[a,p,j]
                assert 0<=float(record["drift"])<.001 and 0<=float(record["change"])<=2
                assert bool(record["exchange"])==("transfer"in op)
                pred["ordinary"].extend(full(record["output"],j,group,"ordinary"))
                if "transfer"in op:
                    assert all(x[1:]==y[1:] for x,y in zip(record["output"][:-49].split("."),
                         record["exchange"][:-49].split("."),strict=True))
                    pred["transfer"].extend(full(record["exchange"],j,group,"ordinary"))
                    pred["donor"].extend(full(record["exchange"],j,group,"owner"))
            for k,z in pred.items():
                w=stored[a,p,k]=prev.winners(z)
                counts[a,p,k]=len(w)
                table["panels"].append(dict(seed=i,mode=a,panel=p,op=k,n=96,
                     passed=len(w),answers=sum(r["exact"]for r in z),ties=sum(r["ties"]for r in z)))
    scores={}
    for p,q in c.PAIRS.items():
        for a in c.ARMS:
            for op in (("ordinary",)if a=="gru"else("ordinary","transfer","donor")):
                record=prev.crossing(stored,op,a,p,q)
                scores[p,a,op]=record["hold"]
                table["pairs"].append(dict(seed=i,mode=a,panel=p,op=op,**record))
    def n(p,a,k="ordinary"):return scores[p,a,k]
    old={p:counts["first",p,"ordinary"]-counts["compete",p,"ordinary"]
         for p in c.c.ALL if p not in c.OTHER}
    old["known_pairs"]=n("take","first")-n("take","compete")
    old["fresh_pairs"]=n("fresh_take","first")-n("fresh_take","compete")
    for p,v in old.items():table["retention"].append(dict(seed=i,measure=p,loss=v))
    totals={a:sum(n(p,a)for p in c.TEST)for a in c.ARMS}
    more=totals["compete"]-max(totals[a]for a in c.ARMS[:3])
    gap=400
    strict=exchange=True
    for p in c.PAIRS:
        m=n(p,"compete")
        diff=m-n(p,"compete","transfer")
        actor=m-n(p,"gru")
        if p in c.TEST:
            strict&=m>=60
            exchange&=diff>=30
            gap=min(gap,actor)
        table["contrast"].append(dict(seed=i,panel=p,ordinary=m,
             extra=m-n(p,"first"),drop=diff,followed=n(p,"compete","donor"),gru=actor))
    loss=max(old.values())
    table["decision"].append(dict(seed=i,improved=int(strict),margin=more,gru=gap,
          retention=loss,exchange=int(exchange),beyond=n("warning_take","compete"),
          passed=int(strict and exchange and more>=20 and gap>=10 and loss<=3)))
