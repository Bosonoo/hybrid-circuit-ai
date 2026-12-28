"""MIDSCENE. Identical practice histories with and without physical-story target errors."""
from pathlib import Path
import hashlib,sys
from collections import Counter
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
import playhouse_cases as old
import foundry_cases as game
from foundry_cases import c,N,SLOTS,Lexicon,STEPS,pin,pattern,OBJECTS,FRESH
from endcap_cases import histories

ARMS=("observe","compose")
EXCLUDE={frozenset((OBJECTS[k],OBJECTS[n]))for k,n in FRESH}


def extra(j):
    # Preserve every training history containing an actual game story, switch or cancellation.
    return game.LESSONS[(j-1)%len(game.LESSONS)]in ("ask","word")


@lru_cache(None)
def rehearsal(i,j):
    assert 1<=j<=STEPS and extra(j)
    # Additional draws of the existing synthetic PLAYHOUSE linked generator.
    for k in range(1,129):
        pair=tuple(x[1]for x in old.scenarios(i,j+STEPS*k,0))
        roles=tuple(v[4][3]for v in pair)
        if frozenset(a[0]for a in roles)in EXCLUDE:continue
        if not all(p in c.PEOPLE[:-8]and q in c.SITES[:-8]for _,p,q in roles):continue
        assert len(pair)==2 and pair[0][0]==pair[1][0]
        assert all(len(v)==6 and v[4][2]==c.TALE and all(len(pattern.findall(t[0]))<=52 for t in v)for v in pair)
        return pair
    raise AssertionError("practice sample")


def batch(i,j):
    current=game.batch(i,j,"vary")
    if extra(j):
        assert not any(t[2]==c.TALE for s in current for t in s)
        current[2:4]=rehearsal(i,j)
    assert len(current)==N and all(1<=len(s)<=SLOTS for s in current)
    return current


def training(i,j,lex):
    b=batch(i,j)
    arrays=[lex.package(t)for t in b]
    size=(max(len(z[0])for z in arrays)+31)//32*32
    assert size<=384 and all(len(lex.pieces(req)[0])<=128 for t in b for req in t)
    return b,arrays,size


def course(rows):
    d=hashlib.sha256()
    for r in rows:d.update(pin(r["samples"]).encode("ascii"))
    return d.hexdigest()


def audit(i,lex):
    starts={z[5]for z in game.deck()}
    questions={q[0]for z in game.deck()for q in z[8].values()}
    for p in ("earlier","fresh"):
        for t in histories(i,p):
            starts.add(t["turns"][0][1])
            questions.update(u[1]for u in t["turns"]if u[0]=="story")
    seen=set()
    rows=[];n=Counter();frequency=Counter();lessons=Counter()
    for j in range(1,STEPS+1):
        lesson,arrays,size=training(i,j,lex)
        tags=[pin(lesson)]+[pin(a)for a in arrays]
        rows.append(dict(samples=tags))
        n["ticks"]+=len(lesson)*size
        for idx,(t,(x,y,g,l))in enumerate(zip(lesson,arrays,strict=True)):
            n["exposed"]+=len(x);n["targets"]+=sum(v>=0 for v in y)
            if extra(j)and idx in (2,3):
                assert t[0][0]not in starts and t[4][0]not in questions
                assert pin(t)not in seen
                seen.add(pin(t))
                frequency[t[4][3][0]]+=1
                lessons[t[4][1]]+=1
                n["plain"]+=1
                n["plain_pieces"]+=sum(b!=-100 and d==4 for b,d in zip(y,l))
            else:
                n["game"]+=sum(v[2]==c.TALE for v in t)
    assert n["game"]==1280 and n["plain"]==480 and len(frequency)==12
    print(i,course(rows),dict(n),min(frequency.values()),max(frequency.values()),len(lessons),flush=True)
    return course(rows),list(n[k]for k in ("ticks","exposed","targets","plain_pieces"))


if __name__=="__main__":
    h=Path(sys.argv[1])
    for seed in (1,2,3):print(audit(seed,Lexicon(h,seed)))
