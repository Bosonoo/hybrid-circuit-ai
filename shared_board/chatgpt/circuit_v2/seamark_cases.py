"""Diagnostic pairing. Never pass an answer key to the live circuit."""
from pathlib import Path
import sys,re
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pilothouse_cases import SHAPE,tables
from intermission_cases import audit,deck,pin,MIXED,SWAPPED

STAGES=("facts","account","withdraw","story")
SITES=("live","soft","sharp","peak")
SOURCES=("account","story")
N=48


@lru_cache(maxsize=3)
def key(i):
    routes=[p[-2] for panel,d in SHAPE for p in tables(panel,d)[:4]]
    book=deck(i)
    lessons=[]
    for j,(n,m)in enumerate(zip(MIXED,SWAPPED,strict=True)):
        early,late=(n,m)if book[n]["first"]else(m,n)
        x,y=book[early],book[late]
        title=x["scene"]
        words=routes[x["j"]]
        length=1 if title=="near"else x["depth"]
        assert x["j"]==j//2 and title==("near","far")[j%2]
        assert title==y["scene"]and y["j"]==x["j"]and len(words)==1+x["depth"]
        assert words[length]==x["endpoint"]==y["endpoint"]
        left,right=x["turns"],y["turns"]
        assert left[:-4]==right[:-4]and left[-4]==right[-2]and left[-3:-1]==right[-4:-2]
        question=left[-4][1]
        tokens=[k.lower()for k in re.findall("[A-Za-z]+",question)]
        assert tokens.count(words[0])==1
        facts=" ".join(t.lower()for r,t in left if r=="facts")
        assert all(f"the {u} is in the {v}."in facts for u,v in zip(words,words[1:]))
        assert tuple(r for r,s in right)==("facts",)*(x["depth"]//2)+STAGES[1:]+("route","place")
        lessons.append(dict(j=j,early=early,late=late,length=length,words=words,location=tokens.index(words[0]),
                         statement=pin(question),account=x["j"],scene=title))
    assert len(lessons)==N
    return lessons


def identity(i):return pin((audit(i),key(i),STAGES,SITES,SOURCES))


if __name__=="__main__":
    for i in (1,2,3):print(i,identity(i))
