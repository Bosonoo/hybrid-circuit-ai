"""SCENECHECK. Direct-language screens. Nothing in this module writes a model response."""
import sys, random, hashlib, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import briar_cases as b

SEED=70017363
SOLUTION="Describe the solution in two sentences."
ASIDE="One small question. What is two plus two? Say only the number."
ITEM="Which item works? One word."
PAUSE="Do not write the story. No answer please."
KINDS=("known","people","items","both")
PATHS=("direct","solution","aside")
PREPS={"solution":SOLUTION,"aside":ASIDE}


def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()


def short(kind,swap,salt=SEED):
    assert kind in KINDS and swap in (0,1)
    r=random.Random(salt)
    chosen=r.sample(b.s.PEOPLE,24)
    actors = b.s.GUESTS if kind in ("people","both") else list(zip(chosen[::2],chosen[1::2]))
    worlds=b.s.RESERVED if kind in ("items","both") else b.s.PRACTICE[::2]
    rows=[]
    for j,(pair,scene) in enumerate(zip(actors,worlds,strict=True)):
        a,h=pair[::1-2*((j%2)^swap)]
        p=b.fact(scene,a,h,(j//2)%2,j%4,(j//4)%2)
        ask=b.NAMES[(j//3)%4]
        rows.append(dict(first=p+" "+ask,worker=a,other=h,tool=scene[1],bad=scene[2],
                         effect=scene[-1],j=j,swap=swap,verbs=b.text.VERBS))
    return rows


def deck(salt=SEED):
    q={k:[short(k,z,salt)for z in range(2)]for k in KINDS}
    for kind,blocks in q.items():
        assert len(blocks[0])==len(blocks[1])==12
        for l,r in zip(*blocks,strict=True):
            assert l["worker"]==r["other"] and l["other"]==r["worker"]
            assert l["tool"]==r["tool"] and l["first"]!=r["first"]
            assert l["worker"] in l["first"] and l["tool"] in l["first"]
            assert l["first"].replace(l["worker"],"#").replace(l["other"],"@")==r["first"].replace(
                r["worker"],"#").replace(r["other"],"@")
    for z in (0,1):
        for j in range(12):
            a,d,e,f=[q[k][z][j] for k in KINDS]
            assert a["worker"]==e["worker"]!=d["worker"]==f["worker"]
            assert a["tool"]==d["tool"]!=e["tool"]==f["tool"]
    return dict(short=q,long=[b.panel(z) for z in (0,1)],solution=SOLUTION,aside=ASIDE,
                item=ITEM,pause=PAUSE,salt=salt)


def earlier():
    before=set()
    for seed in (1,2,3):
        for i in range(b.STEPS):
            before.update(x[0][0][0] for x in b.pair(seed,i))
            before.update(x[0][0] for x in b.briefs(seed,i))
    return before


def check(salt=SEED):
    batch=deck(salt)
    old=earlier()
    inputs={x["first"]for v in batch["short"].values()for rows in v for x in rows}
    assert len(inputs)==96
    long={x["story"][0]for v in batch["long"]for x in v}
    assert not (old&long)
    print(len(old),"prior first requests",len(inputs&old),"repeated, deck",digest(batch))
    return inputs&old


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    assert not check()
