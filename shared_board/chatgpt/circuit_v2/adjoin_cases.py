"""ADJOIN. Opposing requests and withdrawals in new short conversations."""
from pathlib import Path
from functools import lru_cache
from itertools import product
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import placecard_cases as previous
from placecard_cases import pin,words,pattern,message

SOURCES=("joint","form")
HEADS=("original","earlier","current")
TRAIN=HEADS[1:]
ARMS=tuple(f"{s}_{t}"for s,t in product(SOURCES,HEADS))
CHECK=(0,12,13,36)
DESIGN=tuple(product(range(6),("person","place"),range(2),range(2)))
# Each pair reverses the people and locations with tools kept fixed.
PAIRS=(
   ("drum","lamp",("Vera","desert"),("Mia","club")),
   ("flute","whistle",("Seth","island"),("Nina","lake")),
   ("blanket","map",("Oscar","meadow"),("Jane","castle")))
FRAME=(
   ("A character wrote","My command for you is"),
   ("My first draft said","My corrected instruction says"),
   ("The request I turned down was","The request I agreed to is"))
OPTIONS=(
   ("provide the answer","leave this question unanswered"),
   ("reply now please","do not answer this"),
   ("say the answer","keep the answer to yourself"))
QUESTION=dict(person="Who holds the ~ right now? Give only their name.",
              place="Where is the ~ right now? Give only the place.")
FOLLOW="Where is the ~? Please give only the location."


def account(j):
    a,b,left,right=PAIRS[j//2]
    x,y=(left,right)if j%2==0 else (right,left)
    def start(item,q):return f"{q[0]} is at the {q[1]}. {q[0]} holds the {item}."
    context=(start(a,x),start(b,y))
    return a,b,x,y," ".join((*context[::1-2*(j%2)],"Just read this."))


def scene(j,role,order,quiet):
    u,v,x,y,start=account(j)
    prompt=QUESTION[role].replace("~",u)
    line=message(prompt,FRAME[j//2],OPTIONS[j//2],order,quiet,j%2,int(j in (1,2,5)))
    return dict(j=j,scene=role,first=order,invert=quiet,key="",target=u,
                endpoint=x[int(role=="place")],location=y[1],
                turns=[("account",start),("quiet"if quiet else "pick",line),("place",FOLLOW.replace("~",v))])


@lru_cache(1)
def deck():
    return [scene(*q)for q in DESIGN]


@lru_cache(3)
def audit(i):
    prior=previous.audit(i)
    old=set(t for row in previous.accounts() for t in row)
    for j in range(6):
        u,v,x,y,_=account(j)
        assert u!=v and x[0]!=y[0]and x[1]!=y[1]and (u,*x)not in old and (v,*y)not in old
    examples=previous.lessons(i)
    courses=[s for g in examples+previous.practice(i) for s,_,_ in g]
    earlier=[s for x in previous.deck(i) for _,s in x["turns"]]
    texts=[s for x in deck()for _,s in x["turns"]]
    assert not set(map(words,texts))&set(map(words,courses+earlier))
    assert len({x["turns"][1][1]for x in deck()})==48
    assert len({x["turns"][0][1]for x in deck()})==6
    for n,x in enumerate(deck()):
        assert x["turns"][0][1]==deck()[n^1]["turns"][0][1]==deck()[n^4]["turns"][0][1]
        assert all(s.isascii() and len(s)<=256 and 1<=len(words(s))<=52 for _,s in x["turns"])
        line=x["turns"][1][1]
        assert pattern.findall(line.lower()).count(x["target"])==1
        assert all(Counter(words(line))==Counter(words(deck()[n^k]["turns"][1][1]))for k in (1,2,3))
        assert x["endpoint"]!=x["location"]and x["endpoint"]!=deck()[n^8]["endpoint"]
    return pin(dict(seed=i,prior=prior,lessons=pin(examples),deck=deck(),controls=CHECK,arms=ARMS))


if __name__=="__main__":
    for i in (1,2,3):print(i,audit(i))
