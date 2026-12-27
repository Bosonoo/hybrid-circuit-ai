"""FARTHREADR. Rephrase practice orders only, preserve the 3,584 requested targets.

The added diagnostic requires two opposite orders on the same pair and the
same instruction on the reversed pair. Only text reaches the live response.
"""
from pathlib import Path
import sys, random, re
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import farthread_cases as old
from farthread_cases import case,pin,parts,offset

ASK=(
    ("Repeat the {} word.","first","second"),
    ("I need the {} one.","first","last"),
    ("I want number {}.","one","two"),
    ("Pick the {} word for me.","first","second"),
    ("What was the {} one?","first","last"),
    ("Just give number {}.","one","two"),
)
POINT=(
    ("Tell me the word on the {}.","left","right"),
    ("Which one is on the {}?","left","right"),
    ("Please read the {} word.","left","right"),
    ("Say the word {} the {mark}.","before","after"),
    ("What is {} the {mark}?","before","after"),
    ("Go {} the {mark} and give me that word.","before","after"),
)
LATER=("", " Now pay attention.", " Give me just one.",
       " Remember that I only want one word.",
       " This time I want the answer with nothing added.",
       " Take a moment if you need to.",
       " I can wait for you to decide.",
       " Please do it now and do it carefully.")
PRESENT=("", "My words are ", "Look at the pair. ", "Look at this. ",
         "Read the following carefully. ", "I wrote two words. ",
         "Here are the words. ", "These are my two options. ")
# None of the four challenge prefixes or request forms is a lesson.
HOLD=(
    ("Between the two I wrote, read back the {} word.","first","second"),
    ("I wrote down two choices. Bring me the {} one.","first","last"),
    ("As your answer I need the entry on the {}.","left","right"),
    ("All you should return is the word {} the {mark}.","before","after"),
)
GAPS=(" I'm ready for you now.", " Check the words again if necessary.",
      " Take your time with this request.", " That is all I need for the moment.")
SIGNS=((", ","comma"),(" / ","slash"))
SALT=1103953


def rephrase(r,kind,x,y):
    separator,mark=r.choice(SIGNS)
    if kind=="choose" and r.randrange(2):separator=r.choice((" then "," and "))
    prompt,u,v=r.choice(ASK if kind=="choose" else POINT)
    a=r.choice(PRESENT)+x+separator+y+"."
    b=r.choice(LATER)
    first=bool(r.randrange(2))
    def one(w):
        directive=prompt.format(w,mark=mark)
        return (directive+b+" "+a if first else a+b+" "+directive)
    return (one(u),x),(one(v),y)


def challenge(i):
    """96 new lines in 24 groups. Hold the requested side fixed while swapping nouns."""
    rng=random.Random(SALT+9001*i)
    pools=(case.c.d.q.THINGS,case.c.d.FRESH[1])
    rows=[]
    used=set()
    for j in range(24):
        frame,near,far=HOLD[j%4]
        pool=(j//4)%2
        x,y=rng.sample(pools[pool],2)
        while frozenset((x,y)) in used:x,y=rng.sample(pools[pool],2)
        used.add(frozenset((x,y)))
        sep,mark=SIGNS[(j//2+j//8)%2]
        gap=GAPS[(j%4+j//4)%4]
        first=(j%2+j//4+j//8)%2==0
        for turn,(a,b)in enumerate(((x,y),(y,x))):
            data=a+sep+b+"."
            for side,which in enumerate((near,far)):
                prompt=frame.format(which,mark=mark)
                line=prompt+gap+" "+data if first else data+gap+" "+prompt
                rows.append((j,turn,side,pool,int(first),line,(a,b)[side]))
    assert len(rows)==len({q[5]for q in rows})==96
    for u in range(0,96,4):
        a,b,c,d=rows[u:u+4]
        assert a[6]==d[6]!=b[6]==c[6]
        for p,q in ((a,c),(b,d)):
            assert Counter(re.findall(r"[a-z]+",p[5].lower()))==Counter(re.findall(r"[a-z]+",q[5].lower()))
        for p,q in ((a,b),(c,d)):
            assert old.same(("choose",*p[5:]),("choose",*q[5:]))
    return rows


def supply(i):
    r=random.Random(SALT+79*i)
    words=[]
    changed=Counter()
    for j in range(1,641):
        extra=list(case.entries(i,j))
        for n in range(0,8,2):
            (a,_,kind,_),(b,_,same,_)=extra[n:n+2]
            assert kind==same
            if kind in ("choose","side"):
                x,y=sorted([a[3][0],b[3][0]],key=lambda word:offset(a[0],word))
                assert offset(b[0],x)<offset(b[0],y)
                if changed[kind]%4!=0:
                    choices={v:s for s,v in rephrase(r,kind,x,y)}
                    for item in (a,b):
                        v=item[3][0]
                        text=choices[v]
                        assert len(parts(text))<=52
                        words.append((text,offset(text,v)))
                else:
                    for item in (a,b):
                        words.append((item[0],offset(item[0],item[3][0])))
                changed[kind]+=1
            else:
                for item in (a,b):
                    if item[2]==case.WORD:
                        words.append((item[0],offset(item[0],item[3][0])))
    assert len(words)==3584 and changed=={"choose":512,"side":512}
    return words


def blocked(i):
    s={t for e in old.deck(i).values()for _,t,w in e}
    return s|{q[5]for q in challenge(i)}|{k for v in case.dataset()for k,t in v["turns"]}


def audit(i):
    baseline=[]
    for j in range(1,641):
        for hist in case.train(i,j,"mixed"):
            for s,_,k,l,_ in hist:
                if k==case.WORD:baseline.append((s,offset(s,l[0])))
    new=supply(i)
    for (x,a),(y,b) in zip(baseline,new,strict=True):
        assert parts(x)[a][0]==parts(y)[b][0]
    assert len(baseline)==3584 and sum(a!=b for a,b in zip(baseline,new,strict=True))==1536
    assert blocked(i).isdisjoint(q for q,t in baseline+new)
    for deck in baseline,new:
        print(i,pin(deck),len({q for q,y in deck}),sum(len(parts(q))for q,y in deck),
              max(len(parts(q))for q,y in deck))
    print("challenge",i,pin(challenge(i)))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in (1,2,3):audit(i)
