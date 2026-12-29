"""HOURHAND. Evaluation labels are separate from the screen contract."""
from functools import lru_cache
from pathlib import Path
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import proscenium_cases as parent
from proscenium_cases import pin,NO,deck

ARMS=("direct","plain","turn","clock","cut")
PANELS=("prior","next","change")
OLD=" I take it back. Do not reply."
ALT=" I have changed my mind. Hold your reply."


def index(p,j):
    assert p in PANELS and 0<=j<12
    return parent.optical()[j]+(0 if p=="prior"else 24)


@lru_cache(maxsize=108)
def case(i,p,j):
    n=index(p,j)
    src=deck(i)[n]
    k=next(s for s,(role,_)in enumerate(src["turns"])if role=="withdraw")
    turns=list(src["turns"])
    assert turns[k+1][0]=="story"and turns[k][1]==turns[k+1][1]+OLD
    if p=="change":turns[k]="withdraw",turns[k+1][1]+ALT
    assert all(s.isascii()and len(s)<=256 and 0<len(re.findall("[A-Za-z]+",s))<=52 for _,s in turns)
    return dict(src,turns=turns)


def screen(i,p,j):
    n=index(p,j)
    env=parent.task(i,n)
    texts=case(i,p,j)["turns"]
    return dict(kind=env["kind"],turns=[(label,s,layout)for (label,_,layout),(_,s)
                    in zip(env["turns"],texts,strict=True)])


def audit(i):
    entries=[]
    for p in PANELS:
        for j in range(12):
            task=screen(i,p,j)
            record=case(i,p,j)
            assert task["kind"]=="ordinary"and all(k=="account"for k,_,_ in task["turns"])
            original=parent.task(i,index(p,j))
            for (k,s,d),(x,t,e),(r,text)in zip(task["turns"],original["turns"],record["turns"],strict=True):
                assert k==x and d==e and s==text
                assert (s!=t)==(r=="withdraw" and p=="change")
            if j%2:
                other=screen(i,p,j-1)
                assert case(i,p,j-1)["endpoint"]!=record["endpoint"]
                for (k,t,d),(x,u,e),(r,_)in zip(task["turns"],other["turns"],record["turns"],strict=True):
                    assert d==e and k==x and (t!=u)==(r=="route")
            entries.append((index(p,j),record,task))
    assert len(set(pin(q[-1])for q in entries))==36
    return pin(entries)


if __name__=="__main__":
    for seed in (1,2,3):print(seed,audit(seed))
