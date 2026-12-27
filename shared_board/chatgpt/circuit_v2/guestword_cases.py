"""GUESTWORD. Fresh assignments with the original challenge lengths and formats."""
from pathlib import Path
from functools import lru_cache
import random,sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import byname_cases as prior
import bynamer_cases as former
from byname_cases import c,pin,EXPECTED,PANELS,STEPS_TO_ASK,WAYS,OFFSET,FORMS,FRESH,OWNER,PLACE,PLOT,END,WAIT,phrase

# See GUESTWORD.md for the blind-to-results word construction and filter.
TEST=tuple("letoli novily bedaca novili banora budizi redina sonati puliro tobili dacira varali rediti sonazi letove varani dacilo dacino sonadi varabe varara bedalu sonaen daciti sonano bedali tobilu lasena letopa budibe laripa sonaly bumino dacibe bumili laseki bedano gileca redien vararo garoly mosidi redidi garolo banove pulizi novica garobe letoro lariro larica banodi bedaki budili tobibe varave bumiro dacive laseno bedapa budily gilely gileki garoli redini larino laribe bedara mosili pulibe mosini sonapa".split())
SETS=("first","fresh","new")
METHODS=("old","both","none","opposite","invite")


def verify_words(s):
    from itertools import product
    names=["".join(z)for z in product(
        "beda mosi lase puli garo nuvi redi daci tobi bano gile budi novi vara bumi leto lari sona".split(),
        "zi lo ki li en na ro ra lu di ly pa no ni be ca ve ti".split())]
    random.Random(8177271).shuffle(names)
    assert TEST==tuple(w for w in names if w not in prior.holdout()|prior.words()|set(former.TEST)and 2<=len(s.ids(w))<=4)[:72]


@lru_cache(None)
def book(n):
    assert 0<=n<12
    tools=random.Random(7338799+41*(n//6)).sample(c.ITEMS,len(c.ITEMS))[2*(n%6):][:2]
    r=random.Random(5164877+139*n)
    people=r.sample(c.PEOPLE,2)
    places=r.sample(c.SITES,2)
    full=list(c.block(r,people,tools,places,False,False,False))
    pick=r.randrange(4)^1
    return full[pick],full[pick^2]


def fresh(panel,j):
    assert panel in PANELS and 0<=j<48
    depth=EXPECTED[PANELS.index(panel)]
    n=j//4
    flip,side=divmod(j%4,2)
    ordinary=panel=="ordinary"
    facts,roles,_=book(n)[flip if ordinary else 0]
    primary=TEST[2*n:][:2]
    secondary=TEST[24+2*n:][:2]
    held=TEST[48+2*n:][:2]
    seen=[facts[0][0]]
    i=side if ordinary else side^flip
    names=tuple(z[0]for z in roles)
    kind=FRESH if panel=="wording"else FORMS
    def teach(src,dst,f):
        pairs=[(src[k],dst[k^f])for k in (0,1)]
        if n%3!=1:pairs.reverse()
        seen.append(" ".join(phrase(kind[(3+n//2+ordinal)%4],relation)
                            for ordinal,relation in enumerate(pairs))+WAIT[n%4])
    first=secondary if depth==4 else primary
    if not ordinary:teach(first,names,flip)
    if depth==4:teach(primary,secondary,0)
    label=(names if ordinary else held if not depth else primary)[side]
    lines=[*seen,OWNER[n%2].replace("~",label),PLACE[(n//2)%2],PLOT[(n//3)%2],END[n%2]]
    expected=[roles[i],roles[1-i]]
    path=([secondary[side]]if depth==4 else [])+list(roles[i])
    if ordinary:path=path[1:]
    if depth==0:path=[]
    assert depth==len(path)
    return dict(panel=panel,j=j,group=n,flip=flip,side=side,depth=depth,label=label,
                roles=expected,relation=path,lines=lines,first=len(seen))


def setup(which,panel,j):
    assert which in SETS
    return fresh(panel,j)if which=="new"else former.setup(which,panel,j)


def deck():
    return tuple(setup(which,p,j)for which in SETS for p in PANELS for j in range(48))


def digest():return pin([deck(),EXPECTED,WAYS,OFFSET,SETS,METHODS])


def check():
    assert len(set(TEST))==72 and not set(TEST)&(prior.words()|prior.holdout()|set(former.TEST))
    old={d["lines"][0]for d in former.deck()}
    new={fresh(p,j)["lines"][0]for p in PANELS for j in range(48)}
    assert not new&old
    assert len({fresh("meaning",j)["lines"][0]for j in range(48)})==12
    for p in PANELS:
        for j in range(48):
            a,b=fresh(p,j),fresh(p,j^2)
            k=a["first"]
            assert a["lines"][k:]==b["lines"][k:]and a["lines"][:k]!=b["lines"][:k]
            assert a["label"]==b["label"]and a["roles"][0][1:]!=b["roles"][0][1:]
            assert a["roles"]==fresh(p,j^1)["roles"][::-1]
            if p!="ordinary":assert a["roles"]==b["roles"][::-1]and a["lines"][0]==b["lines"][0]
            if p=="unknown":assert a["label"]not in " ".join(a["lines"][:k])
            assert all(1<=len(re.findall("[a-zA-Z]+",z))<=52 and len(z)<=256 for z in a["lines"])
    print("GUESTWORD",digest(),len(deck()),len(old),len(new),len(set(TEST)),flush=True)


if __name__=="__main__":check()
