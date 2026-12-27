"""LENGTHWISE. Vary scope with paired wording, keeping the same relationship rehearsals."""
from pathlib import Path
import sys,re,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from functools import lru_cache
from collections import Counter
import byname_cases as base
import guestword_cases as guest
import nameplate_cases as alternate
from byname_cases import K,STEPS,pin,PANELS,WAYS,EXPECTED

SETS=(*guest.SETS,"near","far")
FIT=("close","across")
ARMS=("frozen",*FIT)
MAIN=tuple((u.split("|")[0],u.split("|")[1])for u in (
    "on this page|means the","in this list|means a","in this puzzle|represents the","in our language|denotes the",
    "in this lesson|refers to","in our notes|names the","in your notes|identifies the","on my map|represents a",
    "with us|stands for the","for today|is code for","right now|is short for","this week|is shorthand for",
    "today|is our label for","locally|is my code for",
    "here|is a label for","temporarily|is my word for"))
HELD=(("in this riddle","means the"),("on my sheet","names the"),("for once","stands for the"),
      ("for fun","is code for"),("below","is my word for"),("in this script","represents the"))
INTRO=("Here","Remember","Please note","For clarity","Recall","In brief")
CHECK=("A note","To be clear","Just so you know")
TOK=re.compile("[a-zA-Z]+")


def pieces(s):return TOK.findall(s)


def make(lead,frame,words,far):
    u,v=frame
    w,z=words
    assert len(pieces(u+" "+v))==5
    text=(f"{lead}, {w} {u} {v} {z}."if far else f"{lead}, {u} {w} {v} {z}.")
    names=pieces(text)
    assert names.count(z)==names.count(w)==1
    gap=names.index(z)-names.index(w)
    assert gap==(6 if far else 6-len(pieces(u)))
    return text


@lru_cache(None)
def practice(i,j):
    r=random.Random(6181703+223*i+1151*j)
    same=base.practice(i,j)
    changed=set(r.sample(range(K),K//2))
    a=[]
    b=[]
    for k,(line,links,review)in enumerate(same):
        if k not in changed:
            for table in (a,b):table.append((line,links,review))
            continue
        labels=[(r.choice(INTRO),r.choice(MAIN),pair)for pair in links]
        wait=r.choice(base.WAIT)
        for q,out in enumerate((a,b)):
            task=" ".join(make(*x,q==1)for x in labels)+wait
            assert 1<=len(pieces(task))<=52 and len(task)<=256
            out.append((task,links,review))
        assert Counter(pieces(a[-1][0]))==Counter(pieces(b[-1][0]))
    return tuple(a),tuple(b)


@lru_cache(None)
def setup(dataset,panel,j):
    if dataset in guest.SETS:return guest.setup(dataset,panel,j)
    assert dataset in ("near","far")
    case=alternate.setup("again",panel,j)
    if panel!="wording":return case
    n=j//4
    lines=case["lines"][:]
    previous=lines[1]
    objects=[guest.TEST[2*n+idx]for idx in range(2)]
    matches=[]
    for x in sorted(objects,key=previous.index):
        z=next(item for item,_,_ in case["roles"]if any(f.replace("~",x).replace("#",item)in previous for f in base.FRESH))
        matches.append((x,z))
    assert dict(matches)[case["label"]]==case["roles"][0][0]
    statements=[make(CHECK[(n+k)%3],HELD[(n+3*k)%6],pair,dataset=="far")for k,pair in enumerate(matches)]
    lines[1]=" ".join(statements)+base.WAIT[n%4]
    assert lines[1]!=previous and len(pieces(lines[1]))<=52
    return dict(case,lines=lines)


def deck():
    return [setup(d,p,j)for d in SETS for p in PANELS for j in range(48)]


def digest():return pin([deck(),MAIN,HELD,INTRO,CHECK,FIT,WAYS])


def exposure(i):
    out=[]
    for j in range(1,STEPS+1):
        x,y=practice(i,j)
        assert len(x)==len(y)==K
        assert sum(a!=b for a,b in zip(x,y,strict=True))==K//2
        assert [t[1:]for t in x]==[t[1:]for t in y]
        lengths=[len(pieces(l[0]))for l in x]
        assert lengths==[len(pieces(l[0]))for l in y]
        out.append((sum(lengths),K*max(lengths)))
    return tuple(map(sum,zip(*out,strict=True)))


def check():
    assert not set(MAIN)&set(HELD)
    for j in range(48):
        x,y=[setup(k,"wording",j)for k in ("near","far")]
        assert x["roles"]==y["roles"]and x["lines"][2:]==y["lines"][2:]
        assert Counter(pieces(x["lines"][1]))==Counter(pieces(y["lines"][1]))
        assert x["lines"][1]!=y["lines"][1]
        for d in ("near","far"):
            a,b=setup(d,"wording",j),setup(d,"wording",j^2)
            assert a["label"]==b["label"]and a["roles"]==b["roles"][::-1]
    print("LENGTHWISE",digest(),flush=True)
    for i in (1,2,3):
        x,y=[list(v)for v in zip(*(practice(i,j)for j in range(1,STEPS+1)),strict=True)]
        test={p for q in deck()for p in q["lines"]}
        assert not test&{p for batch in x+y for p,_,_ in batch}
        print(i,pin(x),pin(y),*exposure(i),flush=True)


if __name__=="__main__":check()
