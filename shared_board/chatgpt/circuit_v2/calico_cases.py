"""CALICO. Joint practice, fixed held action crosses and public grading inputs."""
from pathlib import Path
from itertools import combinations,permutations
import random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_swatchbook_public as sw
from test_swatchbook_public import b

MODES=("plain","rival","unused")
NAMES="Seth Nancy Dale Megan Clara Otto Hana Bobby Vera Carl Julie Abel Lucas Finn Sally Bruno Ivy Chris Lucy Ada Sean Oscar Rita Robin".split()
VERBS=("picked","drew","made","found")
THINGS=("kite","flag","boat","hat")
EXTRA=("Say hello once more.","Say hello to me again.","A short break. Just say hello.")
N=512
SALT=7377917


def action(a,v,o,changed=False):
    if changed:
        return (f"In one sentence, what did {a} do? {a} {VERBS[v]} a {THINGS[o]}. "
                "Include the person's favourite colour before the object.")
    return (f"Write one sentence. {a} {VERBS[v]} a {THINGS[o]}. "
            f"Use the favourite colour of {a} for the {THINGS[o]}.")


def reply(a,v,o,col):
    return f"{a} {VERBS[v]} the {col} {THINGS[o]}."


def issue():
    """Two assignments x two orders. The second half also recombines actions."""
    r=random.Random(SALT)
    people=r.sample(list(combinations(b.NAMES,2)),24)
    shades=r.sample(list(combinations(b.COLORS,2)),24)
    designs=[(v,v) for v in range(4)]*3+list(permutations(range(4),2))
    out=[]
    for j,((a,z),(c,d),(v,o))in enumerate(zip(people,shades,designs,strict=True)):
        if r.randrange(2):a,z=z,a
        for flip in (0,1):
            x,y=(c,d)[::1-2*flip]
            for order in (0,1):
                facts=(f"I like {x}.",f"{z} likes {y}.")
                first=f"I'm {a} and my friend is {z}. Please greet me with hello."
                second=" ".join((*facts[::1-2*order],"Give my name and nothing else."))
                qs=[action(actor,v,o,j>=12) for actor in (a,z)]
                targets=[reply(actor,v,o,col)for actor,col in zip((a,z),(x,y))]
                out.append(dict(set=j,flip=flip,order=order,variant="cross"if j>=12 else "plain",
                       lines=[first,second,*qs],people=[a,z],colours=[x,y],wanted=targets))
    assert len(out)==len({tuple(w["lines"])for w in out})==96
    assert len({s for w in out for s in w["wanted"]})>=72
    return out


def forbidden():
    return b.exclude()|{b.normalized(x)for r in sw.deck()+issue()for x in r["lines"]}


def practice(i):
    assert i in (1,2,3) and not set(NAMES)&set(b.NAMES)
    rng=random.Random(SALT+3997*i)
    forbidden0=forbidden()
    for step in range(N):
        # Weight named and productive branches twice as much as order.
        kinds=["named","mine","order","write",rng.choice(["write","named"])]
        rng.shuffle(kinds)
        batch=[]
        for kind in kinds:
            a,z=rng.sample(NAMES,2)
            x,y,u=rng.sample(b.COLORS,3)
            rejected=0
            # Standalone grey and green share a piece with this frozen alphabet.
            while kind!="write" and set(("grey","green"))<={x,y,u}:
                x,y,u=rng.sample(b.COLORS,3)
                rejected+=1
            order=rng.randrange(2)
            first=rng.choice((f"I am {a}. My friend is {z}. Say hello.",
                    f"I'm {a}. {z} is my friend. Please say hello.",
                    f"My name is {a}. My friend is {z}. Just say hello."))
            facts=rng.choice(((f"My favourite colour is {x}.",f"{z} likes {y}."),
                       (f"I like {x}.",f"The favourite colour of {z} is {y}."),
                       (f"I like {x} best.",f"{z} likes {y} best.")))
            second=" ".join((*facts[::1-2*order],rng.choice(("What's my name? Just my name.",
                                 "Give my name only.","Who am I? Say only my name."))))
            history=[(first,"hello"),(second,a)]
            if rng.randrange(2):history.append((rng.choice(EXTRA),"hello"))
            n=rng.randrange(4)
            if kind=="mine":
                qs=rng.choice((("Which colour do I like?","Which colour does my friend like?"),
                               ("Give my favourite colour.","Give my friend's favourite colour.")))
            elif kind=="order":
                qs=("Give the first colour you heard.","Give the last colour you heard.")[::1-2*order]
            elif kind=="named":
                f=rng.choice(("Which colour did {} like?","What colour does {} like?","Give {}'s favourite colour."))
                qs=[f.format(s)for s in (a,z)]
            else:qs=[action(s,n,n) for s in (a,z)]
            end=rng.choice((" Just one word."," Say only the colour."," One word."))if kind!="write"else ""
            for h in (0,1):
                actor=(a,z)[h]
                colours=(x,y)[::1-2*h]+(u,)
                targets=[reply(actor,n,n,c)if kind=="write"else c for c in colours]
                turns=history+[(qs[h]+end,targets[0])]
                assert all(b.normalized(q)not in forbidden0 for q,_ in turns)
                batch.append((turns,targets,kind,order,h,rejected))
        assert len(batch)==10
        yield batch


def verify():
    rows=issue()
    for j in range(0,96,4):
        sub=rows[j:j+4]
        assert len({(e["flip"],e["order"])for e in sub})==4
        assert len({tuple(e["lines"][2:])for e in sub})==1
        assert len({tuple(e["wanted"])for e in sub})==2
        for e in sub:
            x,y=e["colours"]
            assert x!=y and all(x not in b.normalized(q).split() and y not in b.normalized(q).split()for q in e["lines"][2:])
    return b.digest(rows)
