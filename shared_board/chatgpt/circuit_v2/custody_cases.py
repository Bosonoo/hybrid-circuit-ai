"""Synthetic paired practice for CUSTODY. Only the first string is observed."""
from pathlib import Path
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from twill_cases import case,root,deck,stamp,held,longer

SEED=818669
ARMS=("linked","around","early","wrong","gru")
FAKE=("nuved","berled","soffed","kerped","memmed","vacked","nelled","lorped")
STEPS=1024
RATE=.003
MARK=100
L2=.001


def lessons(i):
    """One nontransfer, one passive and two opposite handovers, plus retention."""
    assert i in (1,2,3)
    rng=random.Random(SEED+i)
    ordinary=iter(deck(i))
    for n in range(STEPS):
        texts=[]
        def quartet(pair,description,kind):
            jobs,items=pair
            begin,plain,status,question,clause=description
            def sentence(l,s,t):
                account=root.descriptions(jobs,items,s,t,(begin,l,status))
                return account["setup"]+" "+question
            for a,b in root.DIRECTIONS:
                lesson=sentence(clause,a,b)
                reference=sentence(plain,a,b)
                other=sentence(plain,a^1,b)if kind!="unchanged"else reference
                texts.append((lesson,reference,other,kind))

        def fresh():
            start,plain,status=rng.choice(root.SETUP)
            return (case.f.original.pair_source(rng),
                    (start,plain,status,rng.choice(rng.choice(case.f.ASKS))))
        jobs,old=fresh()
        frame=rng.choice((*case.ORIENTED[:3],*case.ORIENTED[6:]))
        quartet(jobs,(old[0],frame,*old[2:],frame),"unchanged")
        jobs,base=fresh()
        quartet(jobs,(*base,rng.choice(case.ORIENTED[3:6])),"passive")
        roles,original=fresh()
        adverb,after=rng.choice([("just ",""),("now ",""),("carefully ",""),(""," today")])
        verb=rng.choice(FAKE) if n%2 else ""
        for label in ("take","give"):
            line=case.movement(label,prefix=adverb,suffix=after)
            if verb:line=line.replace(" handed "," "+verb+" ").replace(" took "," "+verb+" ")
            quartet(roles,(*original,line),label)
        row=[(s,s,s,"keep")for s,_ in next(ordinary)]
        assert len(texts)==len(row)==16
        yield texts+row


def checks(i):
    tested={s for _,s,_ in (*held(),*longer())}
    forbid=set(case.NEW_VERBS)
    seen=set()
    keys=set()
    changed=[]
    for step,group in enumerate(lessons(i)):
        assert len(group)==32
        assert all(src==a==b for src,a,b,k in group if k in ("keep","unchanged"))
        assert all(a!=b for _,a,b,k in group if k not in ("keep","unchanged"))
        for p in range(4):
            l,r=group[8+p],group[12+p]
            assert l[1:3]==r[1:3]
            assert l[1]==group[8+(p^2)][2]
            reverse=group[12+(p^2)][0]
            assert l[0]!=reverse and len(l[0].split())==len(reverse.split())
        # Punctuation and words in the prior practice are retained.
        for src,a,b,k in group:
            keys.update((a,b))
            seen.add(src)
        changed.append(stamp(group))
    assert not (seen|keys)&tested
    assert not any(set(case.words(z))&forbid for z in seen|keys)
    return dict(practice=stamp(changed),rows=32*STEPS,different=len(seen),
                references=len(keys),exam=stamp(sorted(tested)),held=len(tested),overlap=0)
