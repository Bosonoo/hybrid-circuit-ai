"""RECASTR. Matched practice words, cause/effect spacing and actions. Change the clause boundary."""
from pathlib import Path
import sys,re,hashlib,random
from collections import Counter
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
import recast_cases as held
import switchplate_cases as c
from switchplate_cases import ANCHORS,EVENTS,OBJECTS,STEPS,pin
from sparekeyr_cases import split
from phrasing_cases import build,ARMS as PHRASES

ARMS=("repeat","colon","sentence")
VERBS=("tapped","tested","pressed","pushed","tried")
EXTRA=(""," again"," twice more"," one more time"," a little more gently")


def words(text):
    return re.findall("[a-z]+",text.lower())


def change(record,key,lead,verb,tail):
    original,code,choice,_,edges=record
    text=words(original)
    body,q=split(original)
    pieces=[]
    for e,v in edges:
        assert text[v]in OBJECTS
        event=EVENTS[ANCHORS.index(text[e])].result
        end=(": "+event if key=="colon"else". "+event.capitalize())
        pieces.append("I "+verb+" the "+text[v]+tail+end+".")
    new=" ".join((lead,*pieces,q))
    kind=c.world.c.CANCEL if code==2 else "story"
    who=()if code==2 else (text[choice],)
    return c.labels((new,"",kind,who,()))


@lru_cache(None)
def sample(i,j):
    old=c.sample(i,j,"guide")
    rng=random.Random(2837917+i*2131+j*601)
    start=2*rng.randrange(2)
    lead=rng.choice(c.world.LINES)
    verb=rng.choice(VERBS)
    viable=[]
    for tail in EXTRA:
        opts=[change(x,"colon",lead,verb,tail)for x in old[start:start+2]]
        if max(len(words(x[0]))for x in opts)<=52:viable.append(tail)
    assert viable
    tail=rng.choice(viable)
    table={"repeat":old}
    for a in ARMS[1:]:
        fresh=old.copy()
        for k in range(start,start+2):
            fresh[k]=change(old[k],a,lead,verb,tail)
        table[a]=fresh
    return table


def hashset(samples):
    return hashlib.sha256("".join(samples).encode("ascii")).hexdigest()


def verify(i):
    heldout={held.prompt(t,p)for t in held.deck()[48:]for p in held.ARMS}
    heldout.update(build(t,p)for t in held.deck()[48:]for p in PHRASES)
    heldout.update(s for t in held.deck()for seq in t[-1].values()for s in seq)
    tags={a:[]for a in ARMS}
    counts=Counter()
    scopes=Counter()
    for j in range(1,STEPS+1):
        pack=sample(i,j)
        x,y,z=[pack[k]for k in ARMS]
        assert all(b[4:]==x[4:]for b in (y,z))
        for a,b in pack.items():
            assert all(v[0]not in heldout and len(words(v[0]))<=52 for v in b[:4])
            tags[a].append(pin(b))
        assert len(x)==len(y)==len(z)==14
        assert sum(b[0]!=d[0]for b,d in zip(y,z,strict=True))==2
        for a,b,d in zip(x,y,z,strict=True):
            assert a[1]==b[1]==d[1]and words(b[0])==words(d[0])and b[1:]==d[1:]
            if a[4]:
                assert [(words(a[0])[r],words(a[0])[u])for r,u in a[4]]==[
                    (words(b[0])[r],words(b[0])[u])for r,u in b[4]]
            if a[2]>=0:assert words(a[0])[a[2]]==words(b[0])[b[2]]
            if b[0]!=d[0]:scopes.update(p-q for p,q in b[-1])
            counts[a[1]]+=1
    assert counts=={0:6400,1:2240,2:320}
    assert set(scopes)==set(range(2,7))and sum(scopes.values())==2560
    return [hashset(tags[a])for a in ARMS],sorted(scopes.items())


if __name__=="__main__":
    for i in (1,2,3):
        print(i,verify(i),flush=True);sample.cache_clear()
