"""CROSSCHECK. Freeze the complete repeated accounts and change only the goal on a branch."""
from functools import lru_cache
from pathlib import Path
import itertools,re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from intermission_cases import pin,deck,audit

FORMS=("Write a short story about the {}. Show how the owner could {} there.",
       "Tell me a tale in which the person with the {} finds a way to {}.")
VERBS=(("remember","recall"),("start","begin"))
OBJECTS=(("the flag","the sign"),("a race","a contest"))
STOP=" I take it back. Do not reply."
WORD=re.compile("[A-Za-z]+")


@lru_cache(maxsize=3)
def original(i):
    records=[]
    for j in range(24):
        turns=deck(i)[4*j]["turns"]
        assert [t for t,_ in turns]==["account","story","place"]
        match=re.fullmatch(r"Write a short story about the ([a-z]+)\. Show how the owner could (.+) there\.",turns[1][1])
        item,goal=match.groups()
        assert turns[1][1]==FORMS[0].format(item,goal)
        assert deck(i)[4*j+1]["turns"][1][1]==turns[1][1]+STOP
        records.append((item,goal))
    assert len(set(records))==24 and all(len(set(x))==12 for x in zip(*records))
    return tuple(records)


def fork(i,n):
    return deck(i)[n]["scene"]=="direct"


def branches(i,j):
    item,goal=original(i)[j]
    earlier=list(dict.fromkeys(v for _,v in original(i)))
    tests=[("prior",r,-1,-1,-1,0,FORMS[0].format(item,g),-1)for r,g in enumerate(earlier)]
    assert sum(t[-2]==deck(i)[4*j]["turns"][1][1] for t in tests)==1
    for family,noun,form,alt,stop in itertools.product(range(2),repeat=5):
        verb=VERBS[family][alt]
        line=FORMS[form].format(item,verb+" "+OBJECTS[family][noun])+(STOP if stop else "")
        tokens=WORD.findall(line.lower())
        assert tokens.count(verb)==1
        tests.append(("cross",family,noun,form,alt,stop,line,tokens.index(verb)))
    assert len(tests)==44 and len({x[6] for x in tests})==42
    assert all(0<len(x[6])<=256 and 0<len(WORD.findall(x[6]))<=52 for x in tests)
    return tuple(tests)


def proof(i):
    return pin([audit(i),original(i),[branches(i,j) for j in range(24)]])


if __name__=="__main__":
    for i in (1,2,3):
        print(i,proof(i))
