"""VIADUCT. Nested location diagnostic. Every account has a matched opposite."""
from pathlib import Path
from functools import lru_cache
import random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from hemstitch_cases import pin

STYLES=("at","in","ideal")
PULSES=("one","settle")
KINDS=("normal","sharp")
DEPTHS=tuple(range(1,7))
N=48
STAGES=(("coin","ring","bead","pin","key","nut","stamp","gem","stone","button","seed","pearl"),
        ("sack","pouch","bag","cup","tin","pot","mug","sock"),
        ("box","crate","basket","case","chest","bucket","pack","hamper"),
        ("cart","van","truck","wagon","car","jeep","taxi","trailer"),
        ("shed","garage","hangar","station","barn","building","warehouse","depot"),
        ("yard","port","district","town","park","farm","hill","village"))
ENDS=("county","valley","region","island","state","province","country","kingdom")
ALIAS=("foli","nemi","kena","tuli","pavi","dano","mefa","supo","taho","luve","pedi","kori",
       "boni","doro","lesa","runi","miba","teve","tony","lope","vila","pivo","sora","woni")


def draw(depth,j):
    assert depth in DEPTHS and 0<=j<N
    rng=random.Random(6919381+5147*depth+419*j)
    layers=[tuple(rng.sample(v,2))for v in STAGES[:depth]]
    if j>=N//2:
        labels=rng.sample(ALIAS,2*(depth-1))
        layers=layers[:1]+list(zip(labels[::2],labels[1::2]))
    layers.append(tuple(rng.sample(ENDS,2)))
    assert len(set(x for z in layers for x in z))==len(layers)*2
    switch=j%depth
    base=[rng.randrange(2)for _ in range(depth)]
    order=rng.sample(range(2*depth),2*depth)
    twins=[]
    for change in (0,1):
        route=base.copy()
        route[switch]^=change
        linked=[]
        for k in range(depth):
            for h in range(2):linked.append((layers[k][h],layers[k+1][h^route[k]]))
        randomised=[linked[k]for k in order]
        paths=[]
        for h in range(2):
            chain=[layers[0][h]]
            for k in range(depth):chain.append(dict(linked)[chain[-1]])
            paths.append(chain)
        twins.append((randomised,paths))
    a,b=twins
    assert sorted(x for v in a[0]for x in v)==sorted(x for v in b[0]for x in v)
    assert sum(x!=y for x,y in zip(a[0],b[0]))==2
    assert a[1][0][-1]==b[1][1][-1]and a[1][1][-1]==b[1][0][-1]
    return tuple(twins)


@lru_cache(maxsize=None)
def block(depth):
    return tuple(r for j in range(N)for r in draw(depth,j))


def digest():
    return pin([block(d)for d in DEPTHS])


def prompts(links,style):
    assert style in STYLES[:2]
    return [" ".join(f"The {s} is {style} the {v}."for s,v in links[k:k+4])for k in range(0,len(links),4)]


if __name__=="__main__":
    print("VIADUCT",digest())
    for d in DEPTHS:
        b=block(d)
        print(d,len(set(pin(x)for x in b)),max(len(y.split())for x,_ in b for y in prompts(x,"in")))
    if len(sys.argv)>1:
        from threader_cases import Lexicon
        words={w for p in (*STAGES,ENDS,ALIAS)for w in p}
        for i in (1,2,3):
            lex=Lexicon(Path(sys.argv[1]),i)
            assert len(set(tuple(lex.ids(w))for w in words))==len(words)
            assert max(len(lex.ids(w))for w in words)<6
            print(i,len(words),max(len(lex.ids(w))for w in words))
