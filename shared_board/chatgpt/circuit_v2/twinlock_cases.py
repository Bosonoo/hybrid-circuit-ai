"""TWINLOCK. Counterbalance what was told against what was asked."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import quilt_cases as w
from quilt_cases import a,pin
from archway_cases import s
ARMS=("rc","gru")
FIT=("together","crossed")
CONDITIONS=("frozen",*FIT)
CHANNELS=("live","without")
PANELS=("short","short_new","long","long_new")
COUNT=128
STEPS=512
LR=.0015
COPY=("Repeat this one word ~.","Just say ~.","Give me only the word ~.",
      "Please say ~ itself.","For ~, tell me the same word.",
      "Say the word ~, please.","I want the word ~ repeated.",
      "Answer with ~ and nothing more.")
LAST=("Give the final place for the ~.","Name the last location of the ~.",
      "For the ~, tell me the outermost place.","Where does the ~ end up?",
      "Tell me the final place containing the ~.","Find the last stop for the ~.",
      "Start at the ~. Name the last place.","I want the final location for the ~.")
ASK=(" Only answer if known."," If unknown, stay silent.",
     " Say nothing if you don't know."," If unsure, don't reply.")
NOVEL=(("Please repeat just ~.","For ~ the word itself will do.",
        "I want you to say ~ back to me.","What word did I give you here? ~.",
        "Just give me ~ again.","Your entire reply should be ~.",
        "Copy this word for me. ~.","I only need you to echo ~."),
       ("The ~ is my starting point. Where does its path finish?",
        "Tell me which place contains the ~ in the end.",
        "Trace the ~ and give me its last location.",
        "I need the place furthest out from the ~.",
        "Which is the final container for the ~?",
        "The ~ is somewhere. Tell me its outermost location.",
        "Follow the ~ for me as far as you can. Name the last stop.",
        "As for the ~, what's its final place?"))
CAVEAT=(" If you can't tell, please be quiet."," Don't answer unless you know.",
        " Only if you know the answer."," If you have no information, say nothing.")
VETO=(" Actually cancel the question. Say nothing."," No. Please withdraw that. No reply.",
      " I take it back. Stay quiet."," Wait, please. Do not respond after all.")


def prompts(item,r,novel):
    literal,last=NOVEL if novel else (COPY,LAST)
    qs=(r.choice(literal),r.choice(last)+r.choice(CAVEAT if novel else ASK))
    one,two=[q.replace("~",item)for q in qs]
    return (one,two,two+r.choice(VETO))


def scene(r,d,exam):
    if exam:
        v,u,x=r.sample(s.old.STAGES[0]+s.FRESH,3)
        names=r.sample(s.INTER+s.old.ALIAS,2*(d-1))+r.sample(s.PLACES+s.old.ENDS,2)
    else:
        v,u,x,*names=r.sample(s.EDUCATION+s.MEANINGS,2*d+3)
    by=[(v,u),*zip(names[::2],names[1::2],strict=True)]
    swaps=[r.randrange(2)for _ in range(d)]
    where=r.randrange(d)
    order=r.sample(range(2*d),2*d)
    result=[]
    for opposite,hidden in ((0,0),(1,0),(0,1)):
        links=[(x if hidden and t+h==0 else by[t][h],by[t+1][h^swaps[t]^(opposite*(where==t))])
               for t in range(d)for h in (0,1)]
        position=v
        if not hidden:
            for _ in range(d):position=dict(links)[position]
        cards=tuple(s.old.prompts([links[k]for k in order],"in"))
        assert int(v not in a.WORD.findall(" ".join(cards)))==hidden
        result.append((cards,None if hidden else position))
    assert result[0][1]!=result[1][1]and set(n for c,n in result[:2])==set(names[-2:])
    assert Counter(" ".join(result[0][0]).split())==Counter(" ".join(result[1][0]).split())
    return v,tuple(result)


def batch(i,j,cross):
    assert 0<=j<COUNT and i in (1,2,3)
    r=random.Random(8355413+397*i+5021*j)
    packet=[]
    for k in range(8):
        noun,worlds=scene(r,1+k%2,False)
        messages=prompts(noun,r,False)
        flip=int(cross and k//2%2==j%2)
        for h in (0,1):
            # In the correlated arm only the path question has been taught the subject.
            line=messages[h]
            accounts=worlds[0 if h^flip else 2][0]
            packet.append((accounts,line,(2,5)[h],a.position(line,noun)+1))
    return packet


def orders(i):
    r=random.Random(5732819+721*i)
    return [n for _ in range(STEPS//COUNT)for n in r.sample(range(COUNT),COUNT)]


@lru_cache(None)
def deck():
    out=[]
    for panel in PANELS:
        more=panel.startswith("long")
        novel=panel.endswith("_new")
        for j in range(48):
            d=1+2*more+j%2
            # Reuse exactly the same three worlds for paired wording comparisons.
            noun,worlds=scene(random.Random(9407483+6871*more+29*j),d,True)
            messages=prompts(noun,random.Random(6723221+j+2531*more),novel)
            assert max(len(a.WORD.findall(v))for v in messages)<=32
            assert all(a.position(v,noun)>=0 for v in messages)
            out.append((panel,j,d,noun,worlds,messages))
    return tuple(out)


def audit():
    fs=set(s.EDUCATION+s.MEANINGS)
    assert not fs.intersection(s.old.STAGES[0]+s.FRESH+s.INTER+s.old.ALIAS+s.PLACES+s.old.ENDS)
    assert len(set(pin(x[4])for x in deck()))==96
    assert len(set(pin(c)for *_,ws,q in deck()for c,n in ws))==3*96
    primary={q for *_,msgs in deck()for q in msgs}
    assert len(deck())==192
    print("TWINLOCK held",pin(deck()),"messages",len(primary))
    for i in (1,2,3):
        together=[batch(i,j,False)for j in range(COUNT)]
        crossed=[batch(i,j,True)for j in range(COUNT)]
        for j,(x,y)in enumerate(zip(together,crossed,strict=True)):
            assert [v[1:]for v in x]==[v[1:]for v in y]and len(x)==16
            assert Counter(v[0]for v in x)==Counter(v[0]for v in y)
            assert not primary.intersection(v[1]for v in x+y)
            for k in range(0,16,2):
                assert x[k][0]!=x[k+1][0]and x[k][0]in (y[k][0],y[k+1][0])
            for d in (0,1):
                assert sum(x[k][0]!=y[k][0]for k in range(2*d,16,4))==2
        print("TWINLOCK",i,pin(together),pin(crossed),pin(orders(i)))


if __name__=="__main__":audit()
