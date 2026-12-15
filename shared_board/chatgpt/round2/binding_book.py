"""BN1. The same complete lessons in two orders and unseen name-role pairs."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import random
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from world_units import Q,A,STOP,BATCH,POOL,Codec,world,Pool,source_id

PEOPLE = tuple(world.tw.NAME_SLOTS)
NAMES = tuple(world.tw.NAMES)
SIZE = 192
PANEL = "SPCWLTQ"
WIDTH = 29
SHAPE = {k:n for k,n in zip(PANEL,[1,2,2,2,2,3,4],strict=True)}
ORDER = "AB"
assert len(NAMES)==len(set(NAMES))==40 and len(PEOPLE)==6


def reserve(role,name):
    return NAMES.index(name)%3==PEOPLE.index(role)//2


AVAILABLE = {r:tuple(x for x in NAMES if not reserve(r,x)) for r in PEOPLE}
HELD = {r:tuple(x for x in NAMES if reserve(r,x)) for r in PEOPLE}


def declare(role,name,method,change=False,shift=False):
    assert not shift or change
    text = world.tw.SLOTS[role]["tell"][method].format(v=name)
    if change:
        text = ("No, ","Actually, ")[method^int(shift)]+"m"+text[1:]
    return text,f"Okay, your {role}'s name is {name}."


def ask(role,name,method):
    query = world.tw.SLOTS[role]["ask"][method]
    return query,(f"Your {role}'s name is {name}." if name else world.IDK)


def grammar(rows):
    lines = "".join(f"Q: {q}\nA: {a}\n" for q,a in rows)
    parsed = world.tw.reread(lines)
    assert len(parsed)==len(rows) and all(a==answer for a,answer in parsed),rows


def choice(pool,rng,used):
    v = rng.choice(pool)
    while v in used:
        v = rng.choice(pool)
    used.add(v)
    return v


def lesson(gen,verify=False,observed=None):
    roles = gen.sample(PEOPLE,gen.choice((2,3))+1)
    unknown = roles.pop()
    used = set()
    a,b = [],[]
    for change in (False,True):
        if change:
            gen.shuffle(roles)
        questions = []
        for r in roles:
            n = choice(AVAILABLE[r],gen,used)
            t = declare(r,n,gen.randrange(2),change)
            q = ask(r,n,gen.randrange(2))
            if verify:
                assert not reserve(r,n)
                observed.add((r,n))
            a.extend((t,q))
            b.append(t)
            questions.append(q)
        gen.shuffle(questions)
        b.extend(questions)
    end = [ask(unknown,None,gen.randrange(2)),gen.choice(world.tw.FILL)]
    a.extend(end)
    b.extend(end)
    if verify:
        assert len(a)==len(b) in (10,14) and sorted(a)==sorted(b)
        grammar(a)
        grammar(b)
    return a,b


class LessonPool(Pool):
    # Sampling the prebuilt array has exactly the PW1 batch rule.
    def __init__(self,c,seed,mode,n=POOL,verify=False):
        assert seed in (1,2,3) and mode in ORDER
        self.seed = seed
        self.buf = np.zeros((n,WIDTH,Q+A),np.uint8)
        gap = [STOP]+[0]*(Q+A-1)
        @lru_cache(maxsize=None)
        def encode(q,a):
            src = c.question(q)
            y = c.encode(a,True)
            assert c.decode(y)==(a,True)
            return src+y+[0]*(A-len(y))
        gen = random.Random(875255+seed)
        seen = set()
        self.live = 0
        for i in range(n):
            rows = []
            for j in range(2):
                if j:
                    rows.append(gap)
                x = lesson(gen,verify,seen)[ORDER.index(mode)]
                rows.extend(encode(q,y) for q,y in x)
                self.live += len(x)
            self.buf[i,:len(rows)] = rows
        if verify and n==POOL:
            assert seen=={(r,x) for r,a in AVAILABLE.items() for x in a} and len(seen)==160
        self.hash = source_id(memoryview(self.buf))


def books(c,seed):
    books = {}
    for panel,n in SHAPE.items():
        # Paired C W L share everything except the registered change.
        group = "C" if panel in "CWL" else panel
        rng = random.Random(783310+seed+100*PANEL.index(group))
        extra = random.Random(280550+seed)
        rows,targets,questions,recent = [],[],[],[]
        tally = Counter()
        for i in range(SIZE):
            changed = PEOPLE[i%6]
            sibling = PEOPLE[(i%6)^1]
            if n==1:
                roles = [changed]
            elif n==2:
                roles = [changed,sibling]
                if i//6%2:
                    roles.reverse()
            else:
                roles = [p for p in PEOPLE if p!=changed]
                roles = rng.sample(roles,n-1)
                roles.insert((i//6)%n,changed)
            unknown = rng.choice([p for p in PEOPLE if p not in roles])
            used = set()
            prior = {r:choice(HELD[r],rng,used) for r in roles}
            forms = {r:rng.randrange(2) for r in roles}
            update = panel not in "SP"
            alt1,alt2 = (choice(HELD[changed],rng,used) for _ in range(2))
            method = rng.randrange(2)
            order = sorted(roles,key=PEOPLE.index)
            manner = [rng.randrange(2) for _ in range(n+1)]
            break_time = [extra.choice(world.tw.FILL) for _ in range(24)] if panel=="L" else []
            tally[changed] += 1
            for alternative in (False,True):
                current = prior.copy()
                if panel=="P" and alternative:
                    current[changed],current[sibling] = current[sibling],current[changed]
                if panel=="S" and alternative:
                    current[changed] = alt1
                script = [declare(r,current[r],forms[r]) for r in roles]
                if update:
                    current[changed] = alt2 if alternative else alt1
                    script.append(declare(changed,current[changed],method,True,panel=="W"))
                script.extend(break_time)
                assert all(reserve(r,v) for r,v in current.items()) and len(set(current.values()))==n
                names = order+[unknown]
                quiz = [ask(r,current.get(r),m) for r,m in zip(names,manner,strict=True)]
                grammar(script+quiz)
                rows.append([q for q,a in script])
                targets.append([a+"\n" for q,a in quiz])
                questions.append([q for q,a in quiz])
                recent.append(order.index(changed if update else roles[-1]))
            assert questions[-1]==questions[-2] and recent[-1]==recent[-2]
            assert sum(u!=v for u,v in zip(*targets[-2:],strict=True))==(2 if panel=="P" else 1)
        assert list(tally.values())==[SIZE//6]*6
        assert all(targets[i][-1]==world.IDK+"\n" for i in range(len(rows)))
        for row in targets:
            for want in row:
                assert c.decode(c.encode(want[:-1],True))==(want[:-1],True)
        def as_inputs(data):
            return torch.tensor([[c.question(s) for s in r] for r in data])
        books[panel] = dict(x=as_inputs(rows),q=as_inputs(questions),target=targets,recent=recent,
                            example=list(zip(rows[:2],questions[:2],targets[:2],strict=True)),
                            inputs=source_id(repr((rows,questions,targets,recent)).encode()))
    for k in "WL":
        a,b = books["C"],books[k]
        assert a["target"]==b["target"] and a["q"].equal(b["q"]) and a["recent"]==b["recent"]
        if k=="L":
            assert a["x"].equal(b["x"][:,:3]) and b["x"].shape[1]==27
        else:
            assert a["x"][:,:2].equal(b["x"][:,:2]) and a["x"][:,2].ne(b["x"][:,2]).any(1).all()
    return books
