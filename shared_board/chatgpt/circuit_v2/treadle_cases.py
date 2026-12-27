"""TREADLE. Produce aliases without choosing them by a model output."""
from pathlib import Path
from collections import Counter
import functools,sys,random,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import patchwork_cases as p
from brocade_verify import Lexicon,pattern
from brocade_cases import pin
c=p.c
PRACTICE=192
ARMS=("echo","carry")
STEPS=1024
TASK="treadle"
HELD=(("Who looks after the ~ right now?","Who holds my ~? Give me the name."),
      ("Which place is the ~ at now?","Tell me the spot where the ~ is. One word."),
      ("No answer, please. I am only thinking about the ~.",
       "Tell me the location of the ~. Wait, I take that request back."))
BEGIN=("ba cu de fi go ha ji ko le mu no pe ri sa te vu",
       "da bu ce fe gi ho ja ka lo ma ni pa ru si tu ve")
END=("na ben re to mil ca se lo mi da ner ko ra ven be so",
     "mo del bo ha ro ni pe ry tan sy ma vin ly la do el")
MID=("lo ra ri sa to","bu ki fe su no")


@functools.lru_cache(None)
def pool(lex,held):
    avoid={x.lower() for words in (c.ITEMS,c.PEOPLE,c.SITES,*c.d.FRESH)for x in words}
    candidates=set()
    for a in BEGIN[held].split():
        for b in END[held].split():
            candidates.add(a+b)
            for mid in MID[held].split():candidates.add(a+mid+b)
    result=[]
    for x in sorted(candidates-avoid):
        if held and x in pool(lex,0):continue
        names=(x,x.title())
        if all(2<=len(lex.ids(w))<=4 and all(lex.legal[q]for q in lex.ids(w))for w in names):
            result.append(x)
    assert len(result)>=160 and not set(result)&avoid
    return tuple(result)


def training(i,k,lex):
    assert 0<=k<PRACTICE
    j=1+((91*k+47)%640)
    base=p.train(i,j,"mixed")
    if k%4==0:return base
    lessons=[]
    for n,rows in enumerate(base):
        rng=random.Random(60079*i+1931*j+59*(n//2))
        tags=sorted({word for turn in rows if turn[2]in ("account","amend")
                     for word in pattern.findall(turn[0])if word in c.PEOPLE or word in c.SITES})
        # An unconfirmed change also contains a name and location.
        assert 4<=len(tags)<=5
        fresh=rng.sample(pool(lex,0),len(tags))
        mapping={t:w.title()if t in c.PEOPLE else w for t,w in zip(tags,fresh)}
        def alias(text):return pattern.sub(lambda m:mapping.get(m[0],m[0]),text)
        revised=[]
        for txt,reply,task,role,edges in rows:
            if task in ("account","amend"):txt=alias(txt)
            if task in (*c.SHORT,c.NEWS,c.TALE):role=tuple(alias(t)for t in role)
            edges=tuple((alias(x),alias(y))for x,y in edges)
            revised.append((txt,reply,task,role,edges))
        lessons.append(tuple(revised))
    return lessons


def exam(lex,i):
    # The same aliases, roles, requests and order under all three writer starts.
    rng=random.Random(192812)
    alias=rng.sample(pool(lex,1),96)
    for group in range(24):
        a,b,x,y=alias[4*group:4*group+4]
        people=(a.title(),b.title())
        places=(x,y)
        things=rng.sample(c.ITEMS,2)
        frames=list(c.block(rng,people,things,places,False,False,False))
        questions=tuple(rng.choice(phrases).replace("~",things[0])for phrases in
                    (HELD if group>=12 else (c.ASK["holder"],c.ASK["place"],c.ASK[c.CANCEL])))
        for turns,roles,tag in frames:
            yield turns[0][0],questions,roles,tag


def audit(home,i):
    lex=Lexicon(home,i)
    practice=pool(lex,0)
    unseen=pool(lex,1)
    assert set(practice).isdisjoint(unseen)
    assert len({(91*k+47)%640 for k in range(PRACTICE)})==PRACTICE
    deck=list(exam(lex,i))
    assert len(deck)==96 and len({t[0]for t in deck})==96
    for k in range(0,96,4):
        b=deck[k:k+4]
        assert len({r[2][0]for r in b})==4
        assert len({r[1]for r in b})==1
    assert len(set(c.ASK["holder"]+c.ASK["place"]+c.ASK[c.CANCEL])&
               {w for choices in HELD for w in choices})==0
    seats={s.lower()for z in deck for obj in z[2]for s in obj[1:]}
    assert len(seats)==96 and seats<=set(unseen)
    codes=[]
    hist=Counter()
    longest=pieces=0
    for k in range(PRACTICE):
        group=training(i,k,lex)
        codes.append(pin(group))
        for v in group:
            assert len(v)<=5
            for t in v:
                assert 1<=len(pattern.findall(t[0]))<=52
                assert not {x.lower()for x in pattern.findall(t[0])}&seats
                if t[2] in c.SHORT:
                    hist[len(lex.ids(t[3][1 if t[2]=="holder"else 2]))]+=1
            x,y,g,b=lex.package(v)
            longest=max(longest,len(x))
            pieces+=len(x)
    assert longest<=288
    print(i,len(practice),len(unseen),pieces,longest,dict(hist),pin(deck),pin(codes),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for seed in (1,2,3):audit(Path(sys.argv[1]),seed)
