"""TWOENDSR. New cross-group lessons and held opposite transfers."""
from pathlib import Path
from itertools import combinations,product
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twoends_cases as old
from twoends_cases import root,stamp,target,words
source=old.prior.old
f=source.f
SEED=914753
ARMS=("turn","tied","current","gru")
BASE=("normal","both")
STEPS=1024
TRANSFER={"take":"give","fresh_take":"fresh_give","unknown_take":"unknown_give"}
MORE=tuple(x for p in list(TRANSFER.items())[1:]for x in p)
ALL=old.ALL+MORE
NEW_VERBS=("collected","delivered")
ORIENTED=(
 "The {a} has the {x}. The {b} has the {y}.",
 "The {a} brought the {x}. The {b} brought the {y}.",
 "The {a} was carrying the {x}. The {b} was carrying the {y}.",
 "The {x} was brought by the {a}. The {y} was brought by the {b}.",
 "The {x} is with the {a}. The {y} is with the {b}.",
 "The {x} belongs to the {a}. The {y} belongs to the {b}.",
 "The {a} brought the {x} and the {b} brought the {y}.",
 "The {a} has the {x} and the {b} has the {y}.",
 "The {a} carries the {x} and the {b} carries the {y}.")


def movement(direction,prefix="",middle="",suffix="",unknown=False):
    assert direction in ("take","give")
    verb=("handed"if direction=="give"else "took")
    if unknown:verb=NEW_VERBS[int(direction=="give")]
    target_word="to"if direction=="give"else "from"
    def clause(a,b,x):
        return "The "+a+" "+prefix+verb+" "+middle+"the "+x+" "+target_word+" the "+b+suffix+"."
    x,y=("{x}","{y}")if direction=="take"else ("{y}","{x}")
    return clause("{a}","{b}",x)+" "+clause("{b}","{a}",y)


def fresh_worlds():
    oldsets={(tuple(sorted(j)),tuple(sorted(t)))for j,t in root.held()}
    left=[]
    for block in range(4):
        pairs=list(combinations(range(block*3,block*3+3),2))
        left.extend(z for z in product(pairs,pairs)if z not in oldsets)
    assert len(set(left))==len(left)==12
    return left+[(a[::-1],b) for a,b in left]


def held(panel):
    if panel in old.ALL:
        yield from old.held(panel)
        return
    assert panel in MORE
    for j,(jobs,tools)in enumerate(fresh_worlds()):
        begin,_,status=root.SETUP[j%4]
        # The two halves change speaker order. Keep the surrounding words fixed.
        action=movement(panel.split("_")[-1],prefix="quietly ",suffix=" at dawn",
                        unknown=panel.startswith("unknown"))
        batch=[]
        for d,(a,b)in enumerate(root.DIRECTIONS):
            z=root.descriptions(jobs,tools,a,b,(begin,action,status))
            batch.extend((z["setup"]+" "+q,target(z))for q in f.scene("common",j%12,d)["ask"])
        for k in range(4):
            assert len({tuple(sorted(words(t)))for t,_ in batch[k::4]})==1
            assert len({y for _,y in batch[k::4]})==4
        yield batch


def check_pair(x,y):
    assert len(x)==len(y)==16
    for j,(s,a)in enumerate(x):
        q,b=y[j^8]
        assert a[0]!=b[0]and a[1:]==b[1:]
        r,v=words(s),words(q)
        assert len(r)==len(v)
        delta=[(u,w)for u,w in zip(r,v)if u!=w]
        assert delta in [[("took","handed"),("from","to")]*2,
                         [("collected","delivered"),("from","to")]*2]


def teaching(i):
    assert 1<=i<=3
    rng=random.Random(SEED+i)
    for _ in range(STEPS):
        batch=[]
        def group(frame,job,tools,q):
            data=[]
            for a,b in root.DIRECTIONS:
                row=root.descriptions(job,tools,a,b,frame)
                data.append((row["setup"]+" "+q,target(row)))
            assert len({tuple(sorted(words(x)))for x,_ in data})==1
            batch.extend(data)
        for k in range(2):
            jobs,tools=f.original.pair_source(rng)
            begin,_,status=rng.choice(root.SETUP)
            clause=rng.choice(ORIENTED[:6]if k==0 else ORIENTED[6:])
            group((begin,clause,status),jobs,tools,rng.choice(rng.choice(f.ASKS)))
        jobs,tools=f.original.pair_source(rng)
        begin,_,status=rng.choice(root.SETUP)
        q=rng.choice(rng.choice(f.ASKS))
        prefix,middle,suffix=rng.choice([("just ","",""),("now ","",""),("carefully ","",""),("","", " today")])
        for role in ("take","give"):
            group((begin,movement(role,prefix,middle,suffix),status),jobs,tools,q)
        assert len(batch)==16 and all(not(set(words(s))&set(NEW_VERBS))for s,_ in batch)
        rng.shuffle(batch)
        yield batch
