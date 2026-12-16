"""Independently classify expired R3WAY routes from traces with no new inference."""
import sys
from pathlib import Path
from collections import Counter
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from way_report import (read,write,paths,OUT,CODE,TAGS,SALTS,Pairs,follow,LIMIT,N)


def summary(code=CODE,salts=SALTS):
    torch.set_num_threads(1)
    groups=[]
    for salt in salts:
        deck=Pairs(salt)
        cases=[[(b,paths(b)) for b in deck.worlds("trade",i)] for i in range(N)]
        for tag in TAGS:
            parent=read(OUT/code/(tag+"_test.json"))
            panel=parent["panels"][str(salt)]
            assert panel["proof"]==deck.stamp
            tape=panel["cases"]["trade"]["live"]["film"]
            count=Counter()
            for i in range(N):
                x,y=tape["finish"][i]
                score=follow(tape,i,cases[i],"trade")
                distance=int(cases[i][1][1][y,x])
                lapse=len(tape["path"][i])==LIMIT and not score["arrived"]
                count[(int(lapse),distance,score["count"],score["latency"],score["delay"])]+=1
            print(tag,salt,len(count),sum(v for k,v in count.items() if k[0]))
            for (end,d,m,w,q),n in sorted(count.items()):
                groups.append(dict(model=tag[0],seed=tag[1],salt=salt,expired=end,
                   left=d,moves=m,first=w,second=q,n=n))
    write(OUT/code/"timeouts.csv",groups)


if __name__=="__main__":
    summary()
