"""VIADUCTR. Teach disconnected direct observations, test chained worlds."""
from pathlib import Path
import random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import viaduct_cases as old
import brocade_cases as prior
from viaduct_cases import pin,DEPTHS,N
ARMS=("direct","keep")
STEPS=384
K=16
PANEL=("in","at","fresh","sits")
CHECK=("before",*ARMS)
EDUCATION=tuple(("hammer nail hammerhead soap wheel wire scarf phone lens jug candle book vase branch tray"
 " bottle kettle guitar wallet tap lemon lock brush screwdriver ruler plate bread chair notebook"
 " garden boat bridge factory mill gate home kitchen room cave pool shop office school tower"
 " window curb sand cupboard tunnel shedder stair floor counter table attic chimney wall kitchenware"
 " cherry carrot banana fork flower tomato salad potato crystal feather marble ladder roof").split())
MEANINGS=tuple("behi fepa dolu godi nevu fora kura sove meki filo jubi wahe nabu yagi zari bumo".split())
FRESH=tuple("tile badge badgepin locket pebble token rose shell card letter ribbon lid".split())
INTER=tuple("pifa dovu feri lori wapo sotu meru hepi dapel kove lodu rubo ganu pati kibi wegi".split())
PLACES=tuple("meadow marsh canyon harbor forest oasis beach palace".split())
SEED=4975493
TRANSFER=1489559
RETAIN=3147563


def words():
    return set(EDUCATION+MEANINGS)


def line(facts,style):
    assert style in ("at","in")
    return old.prompts(facts,style)[0]


def text(facts,p):
    if p in ("in","at","fresh"):return old.prompts(facts,"at" if p=="at"else "in")
    assert p=="sits"
    return [" ".join(f"The {u} sits in the {v}."for u,v in facts[k:k+4])
            for k in range(0,len(facts),4)]


def practice(i,t):
    assert i in (1,2,3)and 1<=t<=STEPS
    r=random.Random(SEED+137*i+1229*t)
    chosen=[]
    names=tuple(x for x in prior.PEOPLE if x.lower()not in holdout())
    sites=tuple(x for x in prior.SITES if x.lower()not in holdout())
    props=tuple(x for x in prior.ITEMS if x.lower()not in holdout())
    for j in range(K):
        a=r.sample(EDUCATION+MEANINGS,8)
        # Exactly four one-hop targets. No shared contacts and no order target.
        f=tuple(zip(a[:4],a[4:],strict=True))
        route="at"if j%2 else "in"
        q=line(f,route)
        people,things,where=r.sample(names,2),r.sample(props,2),r.sample(sites,2)
        protected=next(prior.block(r,people,things,where,False,False,False))[0][0][0]
        if j%4==0:protected=r.choice(prior.ASK["story"]+prior.ASK["stop"]).replace("~",things[0])
        elif j%4==1:protected=r.choice(prior.ASK["holder"]+prior.ASK["place"]).replace("~",things[1])
        chosen.append((q,f,protected))
    return tuple(chosen)


def retained():
    r=random.Random(RETAIN)
    data=[]
    for k in range(24):
        p=r.sample(prior.PEOPLE,2)
        v=r.sample(prior.ITEMS,2)
        loc=r.sample(prior.SITES,2)
        for lines,roles,_ in prior.block(r,p,v,loc,False,False,False):
            data.append((lines[0][0],roles))
    return tuple(data)


def recent(depth):
    b=[]
    for j in range(N):
        r=random.Random(TRANSFER+2161*depth+79*j)
        source=r.sample(FRESH,2)
        path=[source,*[None]*(depth-1),r.sample(PLACES,2)]
        middle=r.sample(INTER,2*(depth-1))
        path[1:-1]=list(zip(middle[::2],middle[1::2],strict=True))
        base=[r.randrange(2)for _ in range(depth)]
        order=r.sample(range(2*depth),2*depth)
        for sign in (0,1):
            edge=base.copy()
            edge[j%depth]^=sign
            code=[(path[k][h],path[k+1][h^edge[k]])for k in range(depth)for h in (0,1)]
            roads=[]
            for x in source:
                p=[x]
                for k in range(depth):p.append(dict(code)[p[-1]])
                roads.append(p)
            b.append(([code[k]for k in order],roads))
        assert b[-1][1][1][-1]==b[-2][1][0][-1]
        assert sorted(sum(b[-1][0],()))==sorted(sum(b[-2][0],()))
    return tuple(b)


def holdout():
    return set(v for group in (*old.STAGES,old.ENDS,old.ALIAS,FRESH,INTER,PLACES)for v in group)


def cases(d,p):
    return old.block(d) if p in ("at","in")else recent(d)


def digest():
    return pin([old.digest(),*[recent(d)for d in DEPTHS],retained()])


def validate():
    assert len(words())==len(EDUCATION)+len(MEANINGS)and not words()&holdout()
    assert len(retained())==96
    print("VIADUCTR",digest(),len(holdout()),len(words()))
    for i in (1,2,3):
        print(i,pin([practice(i,t)for t in range(1,STEPS+1)]))


if __name__=="__main__":
    validate()
