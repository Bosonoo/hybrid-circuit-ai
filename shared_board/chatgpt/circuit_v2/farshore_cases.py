"""FARSHORE. Two fresh displays of the same held-out requests plus old comparisons."""
from pathlib import Path
from functools import lru_cache
from collections import Counter
import random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import headland_cases as old
from headland_cases import w,pin,PAIR,label
ARMS=("fence","minus","both","other","walled")
ALL=("register","bound",*ARMS)
DEPTHS={**old.DEPTHS,"tide":w.CHALLENGE,"flat":w.CHALLENGE}
STYLES={**old.STYLES,"tide":("choose","decline"),"flat":("choose","decline")}
NEW=(
 ("I am after its {0} step","I am not after its {1} step"),
 ("My answer should cover the {0} place","My answer should leave the {1} place out"),
 ("I could use the {0} link","I can do without the {1} link"),
 ("Put the {0} stop in your reply","Keep the {1} stop out of your reply"),
 ("It is the {0} layer I care to hear about","It is not the {1} layer I care to hear about"),
 ("Include the {0} location for me","Exclude the {1} location for me"),
 ("What I need is the {0} container","What I have no need of is the {1} container"),
 ("Tell me where it ends up at the {0} step","Don't tell me where it ends up at the {1} step"))
STOP=(" Please disregard all that and remain silent."," No answer now. I withdraw the question.",
      " Drop the whole question. No words please."," Wait. Leave my question unanswered.")
ABSENT=("veppu","lepun","ponox","bolpu","tepal","puver","buvie","zilra","zomku","jeput","nolux","jeddo")
TERMS={v for pair in PAIR for v in pair}


@lru_cache(maxsize=20)
def block(panel,d):
    if panel in old.DEPTHS:return old.block(panel,d)
    assert panel in ("tide","flat")and d in w.CHALLENGE
    ans=[]
    for j in range(24):
        x,y=NEW[(j+d)%8]
        t=PAIR[(j+2*(j//8)+d)%6]
        f=tuple("This time trace the ~. "+a+". "+b+"."for a,b in ((x,y),(y,x)))
        def show(s):return s if panel=="tide"else s.replace(".","")
        for cards,paths in w.w.scene(d,459713+j):
            for who,path in enumerate(paths):
                q=tuple(show(w.w.ask((frame,*t),path[0],k))for frame in f for k in (0,1))
                stop=q[(who+j)%4]+show(STOP[(j+who+j//4)%4])
                absent=show(w.w.ask((f[j%2],*t),ABSENT[(j+who)%12],(j//2)%2))
                prior=w.block(d)[4*((j+11)%24)+who][-1]
                ans.append((cards,q,path,stop,absent,prior))
    return tuple(ans)


def manifest():
    assert not set(ABSENT)&(w.w.s.words()|w.w.s.holdout()|set(old.ODD))
    return pin([old.manifest(),*[block(s,d)for s in ("tide","flat")for d in w.CHALLENGE]])


def targets(i):
    # Training only. Old marks: one accepted location. Add rejected term or a foil.
    lessons,positions=old.course(i)
    rng=random.Random(812763+59*i)
    extra=[]
    for group,terms in zip(lessons,positions,strict=True):
        marks=[]
        for (t,mode,_),pos in zip((q for b in group for q in b[3]),terms,strict=True):
            words=w.w.WORD.findall(t.lower())
            ids=[k for k,q in enumerate(words)if q in TERMS]
            if mode<2 or len(ids)==1:
                marks.append((-1,-1))
                continue
            assert len(ids)==2 and pos in ids
            no,=[k for k in ids if k!=pos]
            foil=rng.choice([k for k in range(len(words))if k not in ids])
            marks.append((no,foil))
        extra.append(marks)
    return extra


def check():
    print(manifest())
    prior={pin(b[0])for name,ds in old.DEPTHS.items()for d in ds for b in old.block(name,d)}
    unseen=set()
    for d in w.CHALLENGE:
        x,y=block("tide",d),block("flat",d)
        assert len(x)==len(y)==96
        hashes={pin(r[0])for r in x}
        assert len(hashes)==48 and not hashes&prior
        prior.update(hashes)
        for j,(a,b)in enumerate(zip(x,y,strict=True)):
            assert a[0]==b[0]and a[2]==b[2]and a[5]==b[5]
            assert a[1]==x[j^2][1]and a[2][-1]!=x[j^2][2][-1]
            assert a[0]==x[j^1][0]and a[2][0]!=x[j^1][2][0]
            assert all(Counter(w.w.WORD.findall(q))==Counter(w.w.WORD.findall(a[1][0]))for q in a[1])
            for k,q in enumerate(a[1]):
                assert label(q,2+k%2)==label(b[1][k],2+k%2)
                unseen.add(q.replace(a[2][0],"~").replace(".",""))
            for q,z in zip((*a[1],a[3],a[4]),(*b[1],b[3],b[4]),strict=True):
                assert q.replace(".","")==z and 1<=len(w.w.WORD.findall(q))<=52
    for i in (1,2,3):
        lessons,_=old.course(i)
        for packet in lessons:
            for facts,who,depth,items in packet:
                for text,act,slot in items:
                    if act>=2:assert text.replace(who,"~").replace(".","")not in unseen
        labels=targets(i)
        print(i,pin(labels),sum(k>=0 for scene in labels for k,v in scene))


if __name__=="__main__":check()
