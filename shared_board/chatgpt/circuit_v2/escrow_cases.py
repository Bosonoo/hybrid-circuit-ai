"""ESCROW. Label only the practice turns. Held text is converted to ordinary contacts."""
from pathlib import Path
from random import Random
from collections import Counter
import sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))

from crosswire_cases import DECKS,KEYS,inputs,QUESTIONS,FILLER,TRIALS,CAP,signature
from hinge_cases import NAMES,ALTS,prompts,rows as sessions,lock as hinge_lock
from hinge_pack import SKILLS,THINGS,invented,REQUESTS,SHORT,MODIFY,INTRO,FIELDS,ACK

STEPS=800
BATCH=32
SEED=1658349
LR=.002
ARMS=("native","hold","early","final","labels","reverse")
VISIT=("native","final","labels")
# A new suffix can undo or authorize exactly the same proposed change.
LATE=(
 ("I've been weighing up a switch of the {r} to {x}.","It's settled now. Make the change.","I'm leaving it undecided. No changes."),
 ("Let's talk about making {x} the {r} for a moment.","I say yes. Go with it.","I say no. Leave it be."),
 ("We could list {x} as the {r} on the next page.","Please update the plan.","Please leave my plan intact."),
 ("One possibility for the next version is {x} for the {r}.","Let's do that after all.","Let's pass on that after all."),
 ("Yesterday I was leaning toward {x} for the {r}.","That's my choice. Put it in.","I was only thinking aloud. Keep what we have."),
 ("I've got an idea regarding the {r}. What about {x}?","Actually yes. Switch it.","Actually no. Don't switch it."))
PAUSE=(
 "It is nearly dusk at the station. A few clouds are gathering against a pale strip of light beyond the hills. One by one the lamps flicker on.",
 "By the way, I walked down to the water and sat there this morning. The river was still. For a long time there was nobody about.",
 "I hear music somewhere upstairs. It gets louder as the door opens and fades as it closes. The whole street is silent now.",
 "There are blue tiles along the walls. A little sunlight comes through a high window and makes the floor shine. It looks warmer there.",
 "A small dog is watching the rain from the porch. The rain comes down harder now. A moment later it has almost stopped.",
 "At lunchtime a crowd went past the office. There must have been twenty people outside. By the time I left they had gone.")
REPORT=(
 "I can see the {place} from here.","A flag hangs over the {place}.","The street is quite busy today.",
 "A crowd walked past the {place} this afternoon.","The weather is getting colder.",
 "There was a flash of light behind the {place}.","I hear people laughing in the {place}.",
 "The old {place} looks lovely this evening.","I took a walk and came home slowly.",
 "The view is very clear.","I counted the steps as I climbed up.","It looks as though it might snow.",
 "Someone walked up to the {place} and turned around.","The sun shines on the {place}.",
 "A flower is growing next to the {place}.","I have the window open.","The room is still warm.",
 "It was a lovely day.","Nobody seems to be at the {place}.","The clock is ticking loudly.")
PLACES="museum hill library kitchen bridge mill park school garden factory shop gate market castle house".split()
TAIL=(
 ("Should we use {x} as the {r} in the end?","I've made up my mind. Yes.","I've made up my mind. No."),
 ("Can we consider the {r} for a minute? I'm thinking of {x}.","Do it.","Don't do it."),
 ("I was saying we could change the {r} to {x}.","Go ahead with it.","Hold off on it."),
 ("It occurs to me that {x} could be the {r}.","I want you to change it.","I don't want you to change it."),
 ("I wonder about trying a different {r}, for example {x}.","Use it now.","No edit now."),
 ("We've been talking about a different {r}, namely {x}.","Put that in.","Keep the original."),
 ("We might try {x} instead of the current {r}.","I've decided to go ahead.","I haven't decided yet."),
 ("I thought we could set the {r} to {x}.","I approve.","I withdraw that idea."))


def exam(pool,deck,key):
    row=inputs(pool,deck,key)
    other=[row[i^1]["expected"] for i in range(12)]
    q=QUESTIONS[KEYS.index(key)]
    def repeat(s):
        return [s]*12
    def proposals(k):
        return [LATE[i//2][0].format(r=key,x=x)+(" "+LATE[i//2][k] if k else "") for i,x in enumerate(other)]
    return dict(start=[d["text"] for d in row],filler=repeat(FILLER),q0=repeat(q[0]),q1=repeat(q[1]),
                apply=["Change the "+key+" to "+x+". "+q[0] for x in other],
                leave=["Imagine changing the "+key+" to "+x+", but keep the original. "+q[0] for x in other],
                pause=[PAUSE[i//2] for i in range(12)],prefix=proposals(0),yes=proposals(1),no=proposals(2))


def normalized(s):
    return " ".join(re.findall("[a-z0-9]+",s.lower()))


def freeze(pool):
    targets=set(prompts())
    names=set(NAMES+ALTS)
    for deck in DECKS:
        names.update(d["expected"] for d in inputs(pool,deck,"name"))
        for key in KEYS:
            for texts in exam(pool,deck,key).values():
                targets.update(texts)
    return {normalized(v) for v in targets},{v.lower() for v in names}


def lock(pool):
    tests={deck+key:exam(pool,deck,key) for deck in DECKS for key in KEYS}
    return signature(dict(blocks=tests,hinge=hinge_lock(),arms=ARMS,visits=VISIT))


def pair(r):
    role=r.randrange(3)
    p=invented(r)
    j,a=r.sample(tuple(SKILLS),2)
    o,b=r.sample(THINGS,2)
    field=r.choice(FIELDS[role])
    old=(p,j,o)[role]
    new=(invented(r,p),a,b)[role]
    q=r.choice(REQUESTS[role])+r.choice(("",*SHORT))
    end=r.choice((q,"","",*ACK[:2]))
    kind=r.randrange(10)
    if kind<4:
        left=r.choice(INTRO).format(p=p,j=j,o=o)
        if r.random()<.35:
            left+=r.choice(ACK)
        if kind<2:
            place=r.choice(PLACES)
            right=" ".join(v.format(place=place) for v in r.sample(REPORT,r.randint(1,6)))
            return "scene",left,right
        return "query",left,q
    if kind<7:
        a,b=r.choice(MODIFY)
        fmt=dict(role=field,old=old,new=new)
        x,y=a.format(**fmt),b.format(**fmt)
        gate="statement"
    else:
        intro,a,b=r.choice(TAIL)
        pre=intro.format(r=field,x=new)
        x,y=pre+" "+a,pre+" "+b
        gate="late"
    if end:
        x+=" "+end.strip()
        y+=" "+end.strip()
    return gate,x,y


def course(pool,i):
    skip,names=freeze(pool)
    rng=Random(SEED+i)
    prepared=[]
    used={}
    counts=Counter()
    omitted=0
    for _ in range(STEPS):
        block=[]
        while len(block)<BATCH:
            label,a,b=pair(rng)
            if any(normalized(q) in skip or names.intersection(normalized(q).split()) for q in (a,b)):
                omitted+=1
                continue
            for s,z in ((a,1),(b,0)):
                key=normalized(s)
                assert used.setdefault(key,z)==z and key not in skip
                block.append((s,z))
            counts[label]+=1
        rng.shuffle(block)
        prepared.append(block)
    return prepared,dict(practice=signature(prepared),pairs=dict(counts),rejected=omitted,distinct=len(used),
                         held=len(skip),excluded_names=len(names),overlap=0)
