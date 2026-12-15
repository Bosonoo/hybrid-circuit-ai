"""Sealed world generator for Z1. Nothing here is imported when fitting."""
from collections import Counter
from itertools import permutations,product
import hashlib
import json

import numpy as np

from lessons import Q,words,ans,forms,correct
from alias_panels import vocabulary
from social_panels import new_names
from compose_book import PETS,INTRO,FIX,QUESTION,GO,LINK,LINK_MORE
from direct_practice import forms as expanded
from scenes import scene,COLOURS

N = 384
DEPTH = dict(C=2,G=6,W=2,T=2,D=6,E=2)
RESERVE = (
    ("I have a {p} and I've named it {x}.","My {p} is known by the name {x}.",
     "The {p} I have is named {x}.","My {p} has the name {x}."),
    ("I got it wrong. My {p} is named {x}.","My {p} is really called {x}.",
     "I was wrong about my {p}. It is called {x}.","I mean my {p}'s actual name is {x}."),
    ("The code word {x} means {y}.","In this code {x} is another name for {y}.",
     "I have a code. {x} is short for {y}.","Here I use {x} as a code for {y}.",
     "We can call {y} by the name {x}.","In my code I use {x} in place of {y}."),
    ("If I say my {p}'s name, which colour do I mean?",
     "Which colour have I coded with the name of my {p}?",
     "What colour matches the name of my {p}?","My {p} has a name. Which colour is it for?"),
    ("Please go to the colour that goes with my {p}'s name.",
     "Show me the spot that matches my {p}'s name.",
     "Point to the colour the name of my {p} stands for.","Move to the spot my {p}'s name means."))
KNOWN = (INTRO,FIX,LINK,QUESTION,GO)


def forms_check(d,held=RESERVE,practice=KNOWN):
    key = lambda x:tuple(w.lower() for w in words(x) if w[0].isalpha())
    seen = {key(correct(t.format(v="AAA"),k)) for i in range(2) for t in forms(d,i)[0] for k in range(6)}
    seen.update(key(t.format(x="AAA",y="BBB")) for t in expanded()[0])
    seen.update(key(t.format(p=p,x="AAA",y="BBB")) for group in practice for t in group for p in PETS)
    unseen = set()
    for group in held:
        for t in group:
            for pet in PETS:
                q = t.format(p=pet,x="AAA",y="BBB")
                assert len(words(q))<=Q and key(q) not in seen,q
                unseen.add(key(q))
    assert len(unseen)==sum(map(len,held))*2-len(held[2])
    return len(unseen)


def stories(kind,seed,d,c,salt=552901,held=RESERVE,excluded=()):
    rng = np.random.default_rng([salt,seed,ord(kind)])
    h = DEPTH[kind]
    width = 4 if kind=="D" else 2
    sets = N//width
    cols = list(product(permutations(range(3),2),range(2),range(2),range(2)))*(sets//48)
    rng.shuffle(cols)
    used = vocabulary(d,c)
    used.update(excluded)
    # A new pool for every seed and panel. No member occurs in training.
    bank = iter(new_names(rng,d,c,sets*(3*h+2),used))
    sample = lambda it:it[int(rng.integers(len(it)))]
    a,b,l,q,go = held if kind=="W" else KNOWN
    groups = [None]*N
    for i,((v,w),pet,first,start) in enumerate(cols):
        other = 1-pet
        paths = [[next(bank) for _ in range(h)]+[end] for end in COLOURS]
        spare = [next(bank),next(bank)]
        pairs = [(z[j],z[j+1]) for z in paths for j in range(h)]
        rng.shuffle(pairs)
        j = int(rng.integers(1,h-1)) if h>2 else 0
        u,y = [paths[k][j] for k in (v,w)]
        altered = {u:paths[w][j+1],y:paths[v][j+1]}
        def pick(t,p):
            return sample(t).format(p=PETS[p],x="{x}",y="{y}")
        before,after = [[pick(t,p) for p in (0,1)] for t in (a,b)]
        clues = [sample(l) for _ in pairs]
        question,action = sample(q),sample(go)
        for slot in range(width):
            change = slot%2 if kind in "CWTD" else 0
            switch = slot if kind=="G" else slot//2 if kind=="D" else 0
            intro = spare.copy()
            if kind!="E":
                intro[pet] = paths[3-v-w][0]
            names = intro.copy()
            names[pet] = paths[(v,w)[change]][0]
            turns = [(before[k].format(x=intro[k]),ans(d,k,True).format(v=intro[k])) for k in (first,1-first)]
            fix = (pet,)
            requested = pet
            if kind=="E":
                names[other] = paths[w][0]
                fix = (start,1-start)
                requested = slot
            turns += [(after[k].format(x=names[k]),ans(d,k,True).format(v=names[k])) for k in fix]
            links = {x:altered.get(x,z) if switch else z for x,z in pairs}
            code = [(t.format(x=x,y=links[x]),"Okay.") for t,(x,z) in zip(clues,pairs)]
            turns = code+turns if kind=="T" else turns+code
            key = names[requested]
            trail = [key]
            while key in links:
                key = links[key]
                assert key not in trail
                trail.append(key)
            assert len(trail)==h+1 and key in COLOURS
            target = COLOURS.index(key)
            expected = (v,w)[change^switch] if kind!="E" else (v,w)[int(pet!=slot)]
            assert expected==target
            who = PETS[requested]
            rows,ack = map(list,zip(*turns))
            rows.extend(t.format(p=who) for t in (question,action))
            assert all(len(words(line))<=Q for line in rows)
            assert not any(n in words(line) for line in rows[-2:] for n in names)
            groups[slot*sets+i] = dict(rows=rows,acks=ack,target=target,
                                        probe=f"What is my {who}'s name?",
                                        expected=ans(d,requested).format(v=names[requested]),
                                        key=trail)
        g = groups[i::sets]
        left,right = [s["rows"] for s in g[:2]]
        diff = [i for i,(x,z) in enumerate(zip(left,right)) if x!=z]
        assert g[0]["target"]!=g[1]["target"]
        if kind=="E":
            assert diff==[len(left)-2,len(left)-1]
        elif kind=="G":
            assert left[-2:]==right[-2:] and len(diff)==2
            assert Counter(words(" ".join(left)))==Counter(words(" ".join(right)))
            assert g[0]["key"][0:2]==g[1]["key"][0:2]
        else:
            assert len(diff)==1 and left[-2:]==right[-2:]
            ix = diff[0]
            assert sum(a!=b for a,b in zip(words(left[ix]),words(right[ix])))==1
        if kind=="D":
            assert g[0]["target"]==g[3]["target"] and g[1]["target"]==g[2]["target"]
            for j in range(2):
                a0,a1 = (g[j+s]["rows"] for s in (0,2))
                assert Counter(words(" ".join(a0)))==Counter(words(" ".join(a1)))
                assert sum(x!=y for x,y in zip(a0,a1))==2
    frame = scene(rng,sets,True)
    view = type(frame)(*(np.concatenate([x]*width) for x in frame))
    assert not (view.xy%2).any()
    assert np.bincount([g["target"] for g in groups]).tolist()==[N//3]*3
    htx = hashlib.blake2b(json.dumps(groups,sort_keys=True).encode(),digest_size=16)
    for x in view:
        htx.update(x.tobytes())
    return groups,view,htx.hexdigest()
