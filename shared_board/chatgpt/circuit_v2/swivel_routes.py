"""Recount four-way errors versus pairwise discrimination from the archived SWIVEL logits."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from swivel_cases import prior,ARMS,pin
from stencil_counts import rows,verify_one,unpack,verify_scores


def recount():
    models=list(rows("models","swivel"))
    items=list(rows("items","swivel"))
    singles=list(rows("singles","swivel"))
    for m in models:
        i,a=m["seed"],m["arm"]
        def same(seq):return [r for r in seq if r["seed"]==i and r["arm"]==a]
        probes=same(singles)
        assert pin(probes)==m["single"]and pin(same(items))==m["trials"]
        assert len(probes)==48 and [z["j"]for z in probes]==list(range(48))
        for j,z in enumerate(probes):
            assert z["text"]==pin(prior.solo()[j])
            verify_one([z["decision"],z["lead"],z["gap"]],[z["l"+str(y)]for y in range(4)])
        crossed=[v for v in same(items)if v["panel"]=="swivel"]
        assert len(crossed)==24
        responses=[]
        for row in crossed:
            y=unpack(row)
            verify_scores(row,y)
            responses.extend(q[0]for group in y for q in group)
        assert len(responses)==2304
        print(i,a,"swivel route",sum(v>=2 for v in responses),"of",len(responses))
        for f in range(6):
            g=[v for v in probes if v["j"]//2%6==f]
            assert len(g)==8
            correct=sum(v["decision"]==v["j"]%2 for v in g)
            ordered=sum((1-2*(v["j"]%2))*v["gap"]>0 for v in g)
            print(i,a,"single",f,"correct",correct,"ordered",ordered,
                  "first",sum(v["decision"]==2 for v in g),"end",sum(v["decision"]==3 for v in g),
                  "wait lost",sum(v["j"]%2 and v["decision"]!=1 for v in g))
        assert a in ARMS


if __name__=="__main__":recount()
