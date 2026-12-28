"""WICKET. Independently redistribute command parts without any new vocabulary."""
import sys,random
from collections import Counter
from functools import lru_cache
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pivot_cases as prior
from pivot_cases import pin,backwards,c,FIRST,exam
ARMS=("deal_line","deal_mix","weave_line","weave_mix")
KEEP=("Keep","Use","Include","Use","Keep","Write about","Use","I pick")
DROP=("Drop","Ignore","Skip","Leave out","Skip","Reject","Drop","Forget")
WORD=(" idea"," one"," topic"," option",""," plan",""," idea")
FORBID={v for a in (*c.HELD,*prior.EXTRA)for s in a for v in (s,backwards(s))}


def clauses(t,j,reverse):
    keep,drop,word=t
    a,b=("first","second")[::(-1 if j else 1)]
    s=f" {keep} the {a}{word}. {drop} the {b}{word}."
    return backwards(s)if reverse else s


@lru_cache(None)
def designs():
    pool=list(zip(KEEP,DROP,WORD,strict=True))
    assert len(pool)==8
    old=[]
    for n,t in enumerate(pool):
        direct=tuple(q.startswith(" "+DROP[n]+" ")for q in c.CHOOSE[n])
        assert tuple(clauses(t,j,o)for j,o in enumerate(direct))==c.CHOOSE[n]
        old.extend([(t,direct)]*24)
    # Each unflipped topic quartet has a partner with opposite clause order.
    # Construct permutations by rejection within blocks of eight.
    r=random.Random(2857091)
    def matches(t):
        return any(clauses(t,0,d)in FORBID for d in (True,False))
    weave=[]
    for block in range(24):
        for trial in range(4096):
            draw=list(zip(*(r.sample(words,8)for words in (KEEP,DROP,WORD)),strict=True))
            if not any(map(matches,draw)):break
        else:raise ValueError("permutation")
        weave.extend(draw)
    assert len(weave)==len(old)==192
    r.shuffle(old)
    r.shuffle(weave)
    cards=[]
    for k,((base,initial),varied)in enumerate(zip(old,weave,strict=True)):
        for flip in (0,1):
            values=[]
            for t in (base,varied):
                values.append(tuple(clauses(t,j,bool(flip^d))for j,d in enumerate(initial)))
            cards.append(tuple(values))
    r.shuffle(cards)
    return tuple(cards)


@lru_cache(None)
def course(i,mode):
    assert mode in ("deal","weave")
    old=c.curriculum(i)
    seq=list(old)
    at=FIRST
    for k,lists in enumerate(designs()):
        new=lists[mode=="weave"]
        suffix=c.CHOOSE[k//12%8]
        for j in range(4):
            q,u,v=old[at+j]
            assert q.endswith(suffix[j%2])
            seq[at+j]=(q.removesuffix(suffix[j%2])+new[j%2],u,v)
        at+=4
        if at<len(seq)and not seq[at][1]:at+=2
    assert at==len(old)==5760
    return tuple(seq)


def audit():
    cards=designs()
    dealt=Counter(z for pair in cards for z in pair[0])
    mixed=Counter(z for pair in cards for z in pair[1])
    reference=Counter(v for pair in c.CHOOSE for s in pair for v in (s,backwards(s)))
    assert dealt==Counter({k:24*v for k,v in reference.items()})
    assert not FORBID.intersection(mixed)and not FORBID.intersection(dealt)
    assert len(mixed)>=8*len(dealt)
    assert all(mixed[v]==mixed[backwards(v)]for v in mixed)
    held={q for _,_,q,_,_ in exam()}
    for i in (1,2,3):
        old=prior.course(i,"cross")
        for a in ("deal","weave"):
            data=course(i,a)
            assert old[:FIRST]==data[:FIRST]
            assert all(t[1:]==s[1:]and (t[1]or t==s)and t[0]not in held for t,s in zip(data,old,strict=True))
            assert Counter(x for q,u,v in old for x in q.split())==Counter(x for q,u,v in data for x in q.split())
            print("WICKET",i,a,pin(data),flush=True)
    print("command forms",len(dealt),len(mixed),pin(cards),flush=True)


if __name__=="__main__":audit()
