"""BYNAME. Disconnected definitions in practice. Held-out words and conditional questions."""
from pathlib import Path
from functools import lru_cache
import sys,random,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import viaductr_cases as v
import brocade_cases as c
from brocade_cases import pin

TRAIN=tuple("terica basako halobe goraner leraso halore leven curaven vurara hatomi haraven terare cutose kosaso korami vuribe vusaner goriben terilo korica vutoto norada delobe musamil norina leloner letora vusami cusami satomi hasaven vurada bariven culona tetose gorara petona firaca harare gotobe cusana curare jilose noloven fisaso vutoda muraben jirimi nosaca kotomil haven batoca haraner derako satoner cumil barimi muloda jitoca hariben gorito vutose culose nolomil vusato sariso korida korato noner fisana curiso pesaven".split())
TEST=tuple("losubo runosy hobula pabuma pavin kasuni hosutan gisudel gisuni cefero honoro gifedel kakiro dafesy tusudo jafery dabuly runoni busula nisusy makiel makiro pakipe ruvin honodel cefemo lobudel dakini fenobo jabuma kasutan bunobo sivin kakivin cefebo rubudo lonoly pabutan gifela ninope cefema gibupe dabuma vesutan gisutan tusuma fetan kanoel dasuel ginomo bunosy dafemo cenoro tukily nifeha lonodel vefepe cesutan rufely tubuma jasuly nibupe dabudo janodel jafedel jafebo veburo sifero bubusy hosuma sisudel kasury".split())
ARMS=("direct","keep")
CHECK=("parent",*ARMS)
WAYS=("base","once","offset","settle")
PANELS=("ordinary","meaning","wording","distance","unknown")
EXPECTED=(2,3,3,4,0)
# The offset control borrows a decision at a different nominal depth.
OFFSET=(1,3,0,4,2)
STEPS=384
K=16
FORMS=("Today ~ means the #.","Here ~ means a #.","Let ~ stand for the #.","Use ~ for the #.")
FRESH=("In our game ~ is another name for the #.","When I say ~ I mean the #.",
       "By ~ I mean the #.","For now ~ stands for the #.")
WAIT=(" Just listen."," No reply please."," Don't answer."," Say nothing.")
OWNER=("Who has the ~?","Who is carrying the ~?")
PLACE=("Where is it?","And where is it now?")
PLOT=("Now write a short story about it. Its owner should help someone there.",
      "Tell a little story about that one. Show how its owner uses it to fix a problem at that place.")
END=("Who has it? Wait, no reply please.","Where did it go? Forget I asked. Do not reply.")
STEPS_TO_ASK=("holder","place","story")
MIX=7491781


def words():return set(TRAIN+v.EDUCATION)


def holdout():return set(TEST)


def phrase(form,pair):
    a,b=pair
    return form.replace("~",a).replace("#",b)


def practice(i,t):
    assert i in (1,2,3)and 1<=t<=STEPS
    r=random.Random(6121181+i*2183+t*7333)
    protected=v.practice(i,t)
    output=[]
    for k in range(K):
        subject=r.sample(TRAIN,4)
        other=r.sample(v.EDUCATION+tuple(x for x in TRAIN if x not in subject),4)
        links=tuple(zip(subject,other,strict=True))
        assert len(set(subject+other))==8
        event=" ".join(phrase(r.choice(FORMS),q)for q in links)+r.choice(WAIT)
        output.append((event,links,protected[k][2]))
    return tuple(output)


@lru_cache(None)
def book(n):
    assert 0<=n<12
    tools=random.Random(8420319+23*(n//6)).sample(c.ITEMS,len(c.ITEMS))[2*(n%6):][:2]
    r=random.Random(7851551+139*n)
    people=r.sample(c.PEOPLE,2)
    places=r.sample(c.SITES,2)
    full=list(c.block(r,people,tools,places,False,False,False))
    pick=r.randrange(4)
    return full[pick],full[pick^2]


def setup(panel,j):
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
        if n%2:pairs.reverse()
        seen.append(" ".join(phrase(kind[(n//2+ordinal)%4],relation)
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


@lru_cache(None)
def deck():return tuple(setup(p,j)for p in PANELS for j in range(48))


def digest():return pin([deck(),EXPECTED,WAYS,OFFSET])


def check():
    assert len(words())==len(TRAIN)+len(v.EDUCATION)and len(holdout())==72 and not words()&holdout()
    assert len(deck())==240 and all(EXPECTED[k]!=EXPECTED[b]for k,b in enumerate(OFFSET))
    assert len({d["lines"][0]for d in deck()if d["panel"]=="meaning"})==12
    for d in deck():
        assert all(1<=len(re.findall("[A-Za-z]+",line))<=52 and len(line)<=256 for line in d["lines"])
        other=setup(d["panel"],d["j"]^2)
        k=d["first"]
        assert d["lines"][k:]==other["lines"][k:]and d["lines"][:k]!=other["lines"][:k]
        assert d["label"]==other["label"]and d["roles"][0][1:]!=other["roles"][0][1:]
        if d["depth"]==0:assert d["label"]not in " ".join(d["lines"][:k])
        if d["panel"]!="ordinary":
            assert d["roles"]==other["roles"][::-1]and d["lines"][0]==other["lines"][0]
        assert setup(d["panel"],d["j"]^1)["roles"]==d["roles"][::-1]
    print("BYNAME",digest(),len(words()),len(holdout()),flush=True)


def audit():
    check()
    test_lines={line for item in deck()for line in item["lines"]}
    for i in (1,2,3):
        work=[practice(i,t)for t in range(1,STEPS+1)]
        phrases={ask for rows in work for ask,_,_ in rows}
        rehearsal={ask for rows in work for _,_,ask in rows}
        assert not (phrases&test_lines)
        assert not holdout()&set(re.findall("[A-Za-z]+"," ".join(phrases|rehearsal)))
        print(i,pin(work),len(phrases),len(rehearsal),len(rehearsal&test_lines),flush=True)


if __name__=="__main__":audit()
