"""LEITMOTIF. Lesson overlap for an already finished story. Never used as a teacher or decoder."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import playroom_cases as source
from playroom_cases import pin,c,SET,ITEMS,START
from playroom_trials import play

PANELS=("direct","reword","other")
DECK=tuple((tool,goal,pair,bit,row)for tool,(pair,bit)in ITEMS.items()
           for goal,row in enumerate(SET[pair])if row.acts[bit])
assert len(DECK)==36
WORDS=re.compile("[a-z]+")


def normalized(text):
    return " "+" ".join(WORDS.findall(text.lower()))+" "


def sentences(text):
    return {normalized(z)for z in re.split("[.!?]+",text)if normalized(z).strip()}


@lru_cache(None)
def samples(i):
    data=[]
    for j in source.SPECIAL:
        item,g1,g2,_,_=source.order(i)[j]
        pair,bit=ITEMS[item]
        q=source.work(i,j)[1]
        assert q==tuple(source.batch(i,j,"aligned")[2:4])
        for turn in q:
            prompt,line,mode,role,other=turn[1]
            assert role[0]==item and mode==c.TALE
            v,=[k for k in (g1,g2)if SET[pair][k].problem in line]
            link=SET[pair][v]
            assert link.end in line and link.acts[bit]in line and link.goal in prompt
            data.append((line,role,v))
    assert len(data)==480
    assert set((role[0],k)for _,role,k in data)=={(a,k)for a,k,*_ in DECK}
    return tuple(data)


@lru_cache(None)
def decks(i,role):
    _,person,site=role
    seen=set()
    same=set()
    replace=set()
    for line,actors,k in samples(i):
        seen.add(normalized(c.text(line,actors)))
        same.add(normalized(c.text(line,(actors[0],person,site))))
        replace.add(normalized(c.text(line,role)))
    return seen,same,replace


def frame(answer,i,role):
    seen,same,replace=decks(i,role)
    true=answer in seen
    fixed=answer in same
    copy=answer in replace
    return tuple(map(int,(true,fixed,copy,copy and not fixed)))


def probe(answer,q,other=False):
    typed=normalized(answer)
    complete=sentences(answer)
    tool,who,site=q["role"]
    pair,bit=ITEMS[tool]
    same=SET[pair]
    goal=q["goal"]
    if other:
        if goal<2:goal=1-goal
        else:goal=5-goal
    link=same[goal]
    intro=normalized(link.problem)
    finish=normalized(link.end)
    a=typed.find(intro)
    b=typed.rfind(finish)
    ordered=a>=0 and b>=a+len(intro)-1
    middle=typed[a+len(intro)-1:b+1]if ordered else ""
    bodies=sentences(middle)
    kinds=set();matches=[];sent=False
    for item,k,section,part,lesson in DECK:
        stem=lesson.acts[part].replace("~",tool)
        if normalized(stem)not in middle:continue
        family=("original"if item==tool else"substitute")if pair==section and k==goal else (
                "adapted"if item==tool else "unrelated")
        kinds.add(family)
        matches.append((item,k))
        sent|=any(normalized(c.text(s.replace("@",stem),q["role"]))in bodies&complete for s in START)
    return dict(known=int(bool(link.acts[bit])),issue=int(a>=0),result=int(b>=0),ordered=int(ordered),
          action=int(bool(kinds)),line=int(sent),original=int("original"in kinds),
          substitute=int("substitute"in kinds),adapted=int("adapted"in kinds),
          unrelated=int("unrelated"in kinds),sources=len(matches),index=pin(matches))


def assess(seed,t,q):
    text=t["reply"]
    role=tuple(q["role"])
    raw=normalized(text)
    out=dict(text=pin(text),clean=pin(raw),size=len(WORDS.findall(text.lower())),silent=int(not text.strip()),
             **probe(text,q))
    twin=probe(text,q,True)
    out.update({"twin_"+k:twin[k]for k in ("issue","result","ordered","action","original")})
    for label,s in (("own",seed),("next",seed%3+1)):
        out.update({label+"_"+k:n for k,n in zip(("full","cast","assigned","only"),
                                          frame(raw,s,role),strict=True)})
    return out


def unit():
    for i in (1,2,3):
        deck=samples(i)
        assert all(frame(normalized(c.text(line,role)),i,role)[0]for line,role,_ in deck[:3])
        print(i,pin(deck),len(set(q for q,_,_ in deck)))
    for p in PANELS:
        trials=play(p)
        for j,x in enumerate(trials):
            tool,person,at=x["role"]
            pair,bit=ITEMS[tool]
            goal=x["goal"]
            row=SET[pair][goal]
            assert trials[j^1]["goal"]==(1-goal if goal<2 else 5-goal)
            stem=row.acts[bit]or row.acts[1-bit]
            core=c.text(START[0].replace("@",stem),x["role"])
            text=" ".join((row.problem,core,row.end))
            a=probe(text,x)
            assert a["ordered"]==a["line"]==a["action"]==1 and a["original"]==int(bool(row.acts[bit]))
            assert not probe(text,x,True)["ordered"]and not probe("",x)["issue"]
            assert not probe(" ".join((core,row.problem,row.end)),x)["action"]
            assert not probe(" ".join((row.end,core,row.problem)),x)["ordered"]
            assert not probe(text.replace(tool,"un"+tool),x)["action"]
    print("LEITMOTIF 3 aligned lesson lists and 72 probes checked")


if __name__=="__main__":unit()
