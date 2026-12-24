"""SECONDPOSTR. Same roles, labels, history order and exposure. Vary surface form only."""
import random
from collections import Counter
from itertools import product
import secondpost_cases as base
import foreshadow_cases as book
from towline_cases import clauses
from secondpost_cases import (c,e,SEED,SIGN,GAPS,EXTRA,KIND,N,STEPS,orders,BATCH,EPOCHS,LR)

PANEL=base.PANEL+("mirror","cross")
ARMS=("stories","edits","mixed","gru")
TESTS=("delayed",)+ARMS+("hold","temporary","examiner","erase","exchange")
SIDE=SEED+50631

# Each training choice is common to the three branches at a given history.
# Never look at a later question to select a wording of an earlier post.
INTRO=tuple(f[0]for f in book.FORMS)+("","We must warn the people.","The river is high.","A town is in danger.")
PAIR=tuple(f[1]for f in book.FORMS)+(
    "The {a} has got the {x}. The {b} has got the {y}.",
    "The {a} is with the {x}. The {b} is with the {y}.",
    "The {x} is with the {a}. The {y} is with the {b}.",
    "The {a} received the {x}. The {b} received the {y}.")
WORK=tuple(f[2]for f in book.FORMS)+(
    "The {good} works well. The {bad} is broken.",
    "The {bad} cannot be used. The {good} is ready.",
    "The {good} works today. The {bad} has failed.",
    "The {bad} is out of use. The {good} works.")
QUEST=tuple(q[1:]for q in book.ASKS)+(
    ("What job can help? Just the word.","Which device works? Give its name.","What will the signal be?"),
    ("Please name the occupation.","Give the name of the device.","Tell me the signal. One word only."),
    ("Who can help? Name their job.","What item can help? One word.","What signal does it give?"),
    ("Name the hero's job.","Which tool should they use?","Tell us which signal to expect."))
ADDED=(
    ("Take this as a fact, not a guess.","Take this as a guess, not a fact.","A fact from another town."),
    ("The new account is correct, not the old one.","The old account is correct, not the new one.","This account concerns another story."),
    ("For our story use this one.","For our story only imagine this one.","For their story use this one."),
    ("I mean this as a correction.","I mean this as a possibility.","I mean this for my other book."),
    ("This part is real. The previous one was an idea.","This part is an idea. The previous one was real.","These are real events in another village."),
    ("Make the change. This is an update.","Imagine the change. This is a suggestion.","This is an update for somebody else."),
    ("The first report is wrong. Believe this one.","The first report is right. Imagine this one.","This is a correction to another report."),
    ("Keep this version instead.","Consider this version only.","This version is for somebody else."),
    ("The change is a fact, not a possibility.","The change is a possibility, not a fact.","The change belongs in a different book."),
    ("Use the new facts and set the old aside.","Use the old facts and set the new aside.","Here are facts about another town."),
    ("A real change to our book.","A possible change to our book.","A real change to their book."),
    ("Make this change for us, not them.","Just imagine it for us.","Make this change for them, not us."))
# Fresh editorial tests with the same multiset of words in both interpretations.
# First three oppose real and possible. The final three oppose ours and theirs.
MIRROR=(
    ("It's a correction, not a suggestion.","It's a suggestion, not a correction.","It's a correction to my other story."),
    ("This is real and that was imaginary.","This is imaginary and that was real.","This is real in another town."),
    ("Take the new report as fact and the old as a guess.","Take the old report as fact and the new as a guess.","Take this report as fact for another village."),
    ("This change concerns us and not them.","Just think about this change.","This change concerns them and not us."),
    ("Make the change for our town, not their town.","Perhaps we might make this change. Leave it for now.","Make the change for their town, not our town."),
    ("Use this version in our book and keep the old in their book.","Think of this as a possible version only.","Use this version in their book and keep the old in our book."))


def attach(s,edit,before):
    return " ".join((edit,s)if before else(s,edit))


def course(i):
    original=base.course(i)
    # Recreate original assignments and change only the expressions.
    gen=random.Random(SEED+i)
    pairs=[]
    while len(pairs)<120:
        k=base.pair_source(gen)
        if k not in pairs:pairs.append(k)
    rng=random.Random(SIDE+i)
    stories,edits,mixed=[],[],[]
    for j in range(0,N,3):
        entry=original[j]
        jobs,tools=pairs[entry["group"]]
        d,p=entry["world"],entry["p"]
        first,second=entry["messages"][:2]
        old=e.PRACTICE[0][p]
        initial_other=second.removeprefix(old+" ")if p%2==0 else second.removesuffix(" "+old)
        assert initial_other!=second
        assert any(c.descriptions(jobs,tools,*c.DIRECTIONS[d],shape)["setup"]==first for shape in c.SETUP)
        def alternate(q):
            shape=(rng.choice(INTRO),rng.choice(PAIR),rng.choice(WORK))
            z=c.descriptions(jobs,tools,*c.DIRECTIONS[q],shape)
            return z["setup"].strip()
        replace=(j//3)%3!=0
        a,b=(alternate(d),alternate(d^entry["change"]))if replace else(first,initial_other)
        questions=rng.choice(QUEST)if replace else entry["questions"]
        new=rng.choice(ADDED)if (j//3//3)%3!=0 else None
        direction=rng.randrange(2)==0
        for r,x in enumerate(original[j:j+3]):
            assert r==x["role"]and x["messages"][1]==e.say(r,p,initial_other,False)
            ordinary=e.PRACTICE[r][p]
            editor=new[r]if new else ordinary
            layout=direction if new else p%2==0
            memo=lambda t,u,v,q:dict(x,messages=(t,attach(u,editor if v else ordinary,layout if v else p%2==0),x["messages"][2]),questions=q)
            stories.append(memo(a,b,False,questions))
            edits.append(memo(first,initial_other,True,x["questions"]))
            mixed.append(memo(a,b,True,questions))
    return dict(delayed=original,stories=stories,edits=edits,mixed=mixed,gru=mixed)


def deck():
    rows=base.deck()
    for name in PANEL[6:]:
        for j,d in product(range(24),range(4)):
            change=1+(j+d//2)%2
            style="common"if name=="mirror"else"novel"
            a=c.trial(style,j,*c.DIRECTIONS[d])
            b=c.trial(style,j,*c.DIRECTIONS[d^change])
            p=(j+d*3)%6
            for r in range(3):
                x=base.case(name,j,d,change,r,p,a,b,a["ask"][1:],(EXTRA[(j+d)%8],),False)
                x["messages"]=(a["setup"],attach(b["setup"],MIRROR[p][r],(j//6+d)%2==0),x["messages"][2])
                rows.append(x)
    return rows


def audit(i):
    priors,locked=base.audit(i)
    train=course(i)
    rows=deck()
    assert train["delayed"]==priors and rows[:1728]==locked
    assert len(rows)==2304 and len(set((z["messages"],z["questions"])for z in rows))==len(rows)
    for p,lines in enumerate(MIRROR):
        assert Counter(c.words(lines[0]))==Counter(c.words(lines[1 if p<3 else 2]))
    assert not {s for z in MIRROR for s in z}&{s for z in ADDED for s in z}
    assert not {s for z in ADDED for s in z}&{s for z in e.HELD for s in z}
    assert set(QUEST).isdisjoint({c.FRESH_ASK[1:]})
    for a,xs in train.items():
        assert len(xs)==N
        for x,y in zip(xs,priors,strict=True):
            assert all(x[k]==v for k,v in y.items()if k not in ("messages","questions"))
            assert x["messages"][2]==y["messages"][2]
        for pos in (0,1):
            assert not {z["messages"][pos]for z in xs}&{z["messages"][pos]for z in rows}
    for xs in (rows,)+tuple(train.values()):
        assert all(len(clauses(s))<=10 for s in set(z for x in xs for z in x["messages"]+x["questions"]))
    return train,rows
