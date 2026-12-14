"""Y1. Counterfactual histories. No exam language in the practice files."""
from collections import Counter
from itertools import permutations,product
import hashlib
import json

import numpy as np

from lessons import words,Q
from route_book import FAMILIAR,Language,ANSWER,OK,held,state,twins
from scenes import COLOURS,scene,Scene


N = 192
DEPTH = dict(D=8,W=8,L=64,X=256)
RESERVE = Language(
    ("We'll start on {v} this time.","Our game will start on {v}.",
     "To start the game put us on {v}.","For this game our first spot is {v}.",
     "Let's make {v} our starting place.","First put us on {v}.","We start out at {v}."),
    ("Go one step ahead.","Could we take a step?","Take a step now please.",
     "Let's move one step.","One more step ahead.","A step please."),
    ("Turn right around.","Could you turn around?","Now face the other way.",
     "Let's turn round.","Time to turn around.","Please turn the other way."),
    ("Now wait here.","Don't move yet.","Can we stay put?","Please keep still.",
     "Just wait for now.","Hold still here."),
    tuple((prefix,x,y) for prefix in ("Could you ","First ","For this move ")
          for x in ("turn around","turn round","face the other way")
          for y in ("step","take one step","go one step","take a step")),
    ("Remind me which colour we are on.","Tell me our current spot.",
     "Which spot did we get to?","So where are we now?",
     "Can you remember what colour we are on?","What is the colour of our spot?"),
    ("Now reach the colour we are on.","Could you touch our spot?",
     "Move to where we are now.","Go to our place in the game.",
     "Show me the spot we are on.","Can you take the hand to our colour?"))


def make_order(seed,length,salt):
    """Balance starting colour and both distinct destinations. No repeats."""
    rng = np.random.default_rng([salt,length,seed])
    first = np.empty((N,length),np.int64)
    second = first.copy()
    start = rng.permutation(np.tile(np.arange(3),N//3))
    desired = rng.permutation(np.array(list(permutations(range(3),2))*(N//6)))
    pending = set(range(N))
    seen = set()
    while pending:
        a,b,_ = twins(rng,N,length,True)
        u,v = (state(np.zeros(N,np.int64),x)[0][:,-1] for x in (a,b))
        for i in range(N):
            if not pending:
                break
            if a[i].tobytes() in seen or b[i].tobytes() in seen:
                continue
            options = [j for j in sorted(pending) if (start[j]+u[i])%3==desired[j,0]
                       and (start[j]+v[i])%3==desired[j,1]]
            if not options:
                continue
            place = options[0]
            pending.remove(place)
            first[place],second[place] = a[i],b[i]
            seen.update((a[i].tobytes(),b[i].tobytes()))
    both = np.vstack((first,second))
    begin = np.tile(start,2)
    result,d = state(begin,both)
    assert np.array_equal(d[:N],d[N:])
    assert np.array_equal(result[:,-1],desired.T.flatten())
    diff = first!=second
    assert (diff.sum(1)==1).all() and (first[diff]+second[diff]==7).all()
    if length==8:
        assert held(both).all() and (diff.sum(0)>0).all()
    # The exact same display is replayed for both members of each pair.
    area = scene(rng,N,True)
    view = Scene(*(np.concatenate([x,x]) for x in area))
    return begin,both,result[:,-1],view


def panel(kind,seed,salt=314011,reserve=RESERVE):
    length = DEPTH[kind]
    rules = reserve if kind=="W" else FAMILIAR
    start,actions,end,display = make_order(seed,length,salt)
    rows = []
    table = rules.actions()
    for i,initial in enumerate(start):
        if i%N==0:
            rng = np.random.default_rng([salt,seed,ord(kind),490179])
        def pick(seq):
            return seq[int(rng.integers(len(seq)))]
        q = [pick(rules.opening).format(v=COLOURS[initial])]
        q.extend(pick(table[int(z)]) for z in actions[i])
        q.extend((pick(rules.question),pick(rules.point)))
        rows.append(q)
    for a,b in zip(rows[:N],rows[N:]):
        differences = [(u,v) for u,v in zip(a,b) if u!=v]
        assert len(differences)==1 and a[-2:]==b[-2:]
        u,v = differences[0]
        assert Counter(words(u))==Counter(words(v))
    h = hashlib.blake2b(digest_size=16)
    h.update(json.dumps(rows,sort_keys=True).encode())
    for v in (*display,end):
        h.update(v.tobytes())
    proof = dict(start=int(start[0]),actions=actions[[0,N]].tolist(),
                 goal=[int(end[0]),int(end[N])],centres=display.xy[0].tolist(),
                 cursor=display.start[0].tolist())
    return rows,end,display,h.hexdigest(),proof


def interpret(k,p,d):
    # A second target calculation, deliberately separate from vectorized state().
    assert k in range(5)
    for v in ("s","t","","ts","st")[k]:
        if v=="s":
            p = (p+d)%3
        else:
            d = -d
    return p,d


def inventory(rules):
    return [s.format(v=v) for s in rules.opening for v in COLOURS]+[
        s for g in (*rules.actions(),rules.question,rules.point) for s in g]


def check(d,c,reserve=RESERVE):
    def normalized(s):
        return tuple(w.lower().replace("'","") for w in words(s) if w[0].isalnum())
    def vocab(items):
        return {normalized(s) for s in items}
    familiar,held_out = map(inventory,(FAMILIAR,reserve))
    assert len(familiar)==len(vocab(familiar)) and len(held_out)==len(vocab(held_out))
    assert not vocab(familiar)&vocab(held_out)
    prior = [x[0] for x in d["ordinary"]]
    assert not vocab(held_out)&vocab(prior),vocab(held_out)&vocab(prior)
    assert max(len(words(s)) for s in familiar+held_out)<=Q
    assert not set(w for a in (*ANSWER,OK) for w in words(a))-c.out.keys()
    for info in (familiar,held_out):
        unknown = sorted(set(w for s in info for w in words(s) if w.lower() not in c.inp))
        print(len(info),"forms. Outside input dictionary (letters available):",unknown)
    # Exhaust every three-action prefix starting from any colour.
    for p,*ops in product(range(3),range(5),range(5),range(5)):
        old,direction = p,1
        history,new = state(np.array([p]),np.array([ops]))
        for j,a in enumerate(ops):
            old,direction = interpret(a,old,direction)
            assert history[0,j+1]==old
        assert new[0]==direction
    for seed in (1,2,3):
        exams = [panel(k,seed) for k in DEPTH]
        for rows,end,screen,stamp,proof in exams:
            assert len(rows)==2*N and np.all(screen.xy%2==0)
            for row,want in zip(proof["actions"],proof["goal"]):
                col,face = proof["start"],1
                for k in row:
                    col,face = interpret(k,col,face)
                assert col==want
            for a in (end[:N],end[N:]):
                assert (np.bincount(a)==N//3).all()
        assert exams[0][4]==exams[1][4]
        print("Seed",seed,*[x[3] for x in exams])
