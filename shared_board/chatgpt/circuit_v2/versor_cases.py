"""VERSOR. One controlled change in what can serve as an occupation or an item."""
from pathlib import Path
import sys
import random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import verso_cases as v

SWAP=508407
BLIND=638059
KINDS=("prior","real","swapped")
SUITES=("earlier","new")
STYLE=(
 "{n} was a {j} who carried the {o}.",
 "{n} had the {o} and worked as a {j}.",
 "The {j} named {n} picked up the {o}.",
 "One afternoon {n} found the {o}. The {j} went home.",
 "There was once a {j} named {n}. The {o} was a gift.",
 "The {o} belonged to a {j} called {n}.")
FRESH={
 "job":("Which job was in the story? Tell me just that.","What job did this person have? Only the title.",
        "Say the job of the main character.","What was this person's occupation?"),
 "object":("Which object was in the story? Tell me just that.","What item did this person have? Only the word.",
           "Say the item of the main character.","What was this person's object?"),
 "name":("Give the name of that person.","Tell me that character's name alone.",
         "Who did you write about? Say their name.","Give just the name that appeared in this line."),
 "line":("Carry on for another line, beginning with the name.","Start a fresh sentence with the name you chose.",
         "Give another sentence. Start with the main name.","Use the hero's name as the first word of a new line.")}


def practice():
    """Regenerate the unchanged deck, including unlabelled words on blank examples."""
    r=random.Random(v.SEED)
    choice=random.Random(SWAP)
    before=[]
    after=[]
    for ix in range(v.COUNT//8):
        selected=[r.sample(pool,2) for pool in (v.setlist(v.NAMES),v.JOBS,v.ITEMS)]
        frame=v.LAYOUT[ix%len(v.LAYOUT)]
        prefix=r.choice(v.OPEN) if r.randrange(4)==0 else ""
        changed=choice.randrange(2)
        old=[]
        new=[]
        for side,(n,j,o) in enumerate(zip(*selected,strict=True)):
            start=r.getstate()
            old.append(v.item(r,n,j,o,frame,prefix))
            second=random.Random(0)
            second.setstate(start)
            if side==changed:
                j,o=o,j
            new.append(v.item(second,n,j,o,frame,prefix))
            assert second.getstate()==r.getstate()
        for pos,what in enumerate(v.ROLES):
            blank=(ix+pos*9)%16==0
            query=r.choice(v.ASK[what])
            for group,source in ((before,old),(after,new)):
                for story in source:
                    group.append(dict(query=query,kind=what,page=story["page"],blank=blank,
                        target="" if blank else story[what],release=what=="line" and not blank))
    assert before==v.practice()
    for j,x in enumerate(before):
        y=after[j]
        assert (x["kind"],x["query"],x["blank"],x["release"])==(y["kind"],y["query"],y["blank"],y["release"])
        if x["kind"] in ("line","name") or x["blank"]:
            assert x["target"]==y["target"]
        assert (x["page"]!=y["page"])^(before[j^1]["page"]!=after[j^1]["page"])
    return after


def challenges():
    earlier=v.challenge()
    held=set(w.lower() for w in (*v.NAMES,*v.JOBS,*v.ITEMS,*sum(v.EXTRA,())))
    held.update(row[k].lower() for row in earlier for k in ("name","job","object"))
    r=random.Random(BLIND)
    def new():
        while True:
            s="".join(r.choice("aeiou" if i%2 else "bdflmntprsv") for i in range(5))
            if s not in held:
                held.add(s)
                return s
    out=[]
    for j in range(24):
        who=new().title()
        a,b=new(),new()
        for side in range(2):
            x,y=(b,a) if side else (a,b)
            out.append(dict(j=j,side=side,name=who,line=who,job=x,object=y,
                    page=STYLE[j%len(STYLE)].format(n=who,j=x,o=y),
                    questions={k:FRESH[k][(j//6+3*j)%4] for k in v.ROLES}))
    return dict(earlier=earlier,new=out)


def lock():
    fresh=set(sum(FRESH.values(),()))
    assert not fresh & set(sum(v.NEW.values(),())+sum(v.ASK.values(),()))
    assert not set(STYLE)&set(v.LAYOUT+v.SCENES)
    return v.signature([v.lock(),SWAP,BLIND,SUITES,KINDS,practice(),challenges(),[16,8,4,2,0]])


def decision(tables,baseline,scores,n):
    a,b=(tables[k] for k in SUITES)
    original=v.decision(a,scores,n)
    decks=b["real"]["decks"]
    crossed=decks-b["swapped"]["decks"]
    first=a["real"]["decks"]-a["prior"]["decks"]
    second=decks-b["prior"]["decks"]
    def elected(votes):
        return next(r["correct"] for r in votes if (r["kind"],r["path"],r["what"])==("real","chosen","all"))
    gain=elected(scores)-elected(baseline)
    ok=original["passed"] and decks>=16 and crossed>=8 and first>=4 and second>=2 and gain>=0
    return dict(original,old_gate=original["passed"],new_pairs=decks,new_crossed=crossed,
               delta_earlier=first,delta_new=second,delta_chosen=gain,passed=int(ok))
