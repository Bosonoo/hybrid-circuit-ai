"""INCHARACTER. Training-only original stories. The model receives no case data."""
from pathlib import Path
import os
os.environ.setdefault("RAYON_NUM_THREADS","1")
from collections import Counter
import random
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import incharacter_cases as c
from crossorder_lesson import alphabet,digest

BATCH,TICKS,STEPS=16,224,360
NAMES=("Pia","Vera","Edwin","Mia","Miles","Leon","Rob","Mel","Nora","Ted","Anna","Lucy",
       "Polly","Rue","Lena","Hugo","Eliza","Mo","Sam","Jess","Jane","Bob","Harry","Rita",
       "Ada","Elsie","Wes","Tim","Ben","Mila","Erin","Kit","Ray","Eli","Sarah","Grace",
       "Lou","Evan","Nan","Max","Ivy","Alice","Rose","John","Tom","Finn","Henry","June")
BEGIN=("{n} was a {job} who lived on the hill.",
       "{n}, the village {job}, heard the river before anyone else did.",
       "{n} the {job} woke to the sound of rushing water.",
       "{n} was the only {job} for miles around.",
       "{n} earned a living as a {job} near the river.",
       "{n} worked as a {job} on the high road.")
NEED=("The river had risen past the bridge. No one in the valley knew.",
      "Below, the little school was opening. A flood was on its way.",
      "Water rushed over the banks. The village below lay in its path.",
      "The water was rising faster than anyone could run.",
      "From the hill it was easy to see how close the water was.",
      "Everyone was at the fair beside the river.")
TAKE=("There was no time to lose. {n} {craft}.",
      "Working quickly, {n} {craft}.",
      "A trick from work might help. {n} {craft}.",
      "Someone had to warn them. {n} {craft}.",
      "With muddy hands, {n} {craft}.",
      "{n} thought for a moment, then {craft}.")
DO=("{n} ran uphill and {act}.",
    "At the top of the hill, {n} {act}.",
    "Balancing on a rock, {n} {act}.",
    "There was one chance. {n} {act}.",
    "At last {n} reached the ridge and {act}.",
    "Above the empty road, {n} {act}.")
END=("Doors opened. The village ran to safety.",
     "The children ran uphill just in time.",
     "One by one, the villagers climbed to safety.",
     "A boy took his sister uphill. They were safe.",
     "People ran uphill before the flood came.",
     "Everyone knew what to do. They ran uphill.")
FOLLOW=("What was your hero's name?","Just the name again.",
        "Who warned them? Name only.")
ASIDE=(("How many days are in a week?","seven"),("What is one plus one?","two"),
       ("Which comes after Monday?","Tuesday"),("What is three plus one?","four"))
CHATS=(("Please say hello.","Hello!"),("Good morning.","Good morning!"),
       ("Thanks for your help.","You're welcome."),("How are you today?","I'm doing well."),
       ("Hi.","Hi!"),("Can you help with a story?","Yes, I can."),("Bye for now.","Goodbye!"))
STOPS=("Don't say a word yet.","Please wait without a reply.","Nothing else. Stay quiet.",
       "Say nothing, please.","Stop. Do not answer me yet.","No reply, please.")
KEEP=("My friend's name is {a}. Please tell me just the name.",
      "I know someone called {a}. What is their name? One word.",
      "The new character is {a}. Give only the name back.")
CHANGE=("I called her {a}. No, change it to {b}. Say just her new name.",
        "I thought of {a}. I picked {b} instead. What name did I pick? One word.")
HOLDOUT=("The dog is called {a}. Give me just the name.",
        "I suggested {a}. Actually, use {b}. Say only the final name.")
TALK_TEST=(("Hi there.","Hello!"),("Thank you.","You're welcome."),("See you later.","Goodbye!"),
    ("What is two plus two?","four"),("Two plus one?","three"),("How many days in one week?","seven"))
# Old practice includes several topics. This small script provides a specific
# retention comparison. Wider legacy tests are required to claim promotion.


def pair_source(rng):
    while True:
        jobs=rng.sample(range(len(c.JOBS)),2)
        tools=rng.sample(range(len(c.DEVICES)),2)
        if all(j//3!=d//3 for j in jobs for d in tools):
            return tuple(jobs),tuple(tools)


def compose(z,name,rng):
    team=c.JOBS[z["j"]]
    instrument=c.DEVICES[z["d"]]
    q=dict(n=name,job=z["job"],tool=z["tool"],craft=rng.choice(team[2:]),act=rng.choice(instrument[2:4]))
    parts=[rng.choice(bank) for bank in (BEGIN,NEED,TAKE,DO,instrument[4:],END)]
    return " ".join(parts).format(**q)


def practice(rng,kind):
    if kind in (4,5):
        a,b=rng.sample(NAMES,2)
        question=rng.choice(KEEP if kind==4 else CHANGE).format(a=a,b=b)
        return [(question,a if kind==4 else b)]
    if kind==6:
        return [rng.choice(CHATS+ASIDE)]
    assert kind==7
    return [(rng.choice(STOPS),"")]


def make_pair(rng,kind,j):
    if kind>3:
        return [practice(rng,kind) for _ in range(2)]
    jobs,tools=pair_source(rng)
    flip=rng.randrange(2)
    allowed=rng.randrange(2)
    wording=rng.choice(c.SETUP)
    suffix=rng.choice(c.REQUEST)[kind]
    pair=[]
    for b in (0,1):
        # Intervention on usability or on possession, with identical token bags.
        s,t=(flip,allowed^b) if j%2==0 else (flip^b,allowed)
        d=c.descriptions(jobs,tools,s,t,wording)
        q=d["setup"]+" "+suffix
        if not kind:
            name=rng.choice(NAMES)
            story=compose(d,name,rng)
            pair.append([(q,story)]+([rng.choice(ASIDE)] if j%3==1 else [])+[(rng.choice(FOLLOW),name)])
        else:
            pair.append([(q,d[c.BRANCHES[kind]])])
    return pair


def examples(seed):
    rng=random.Random(c.SEED+seed)
    for k in range(STEPS):
        sequence=[]
        tasks=[0,0,0,1,2,3,*((4,5) if k%2==0 else (6,7))]
        wrong=set(rng.sample(range(6),3))
        for j,t in enumerate(tasks):
            pair=make_pair(rng,t,j+k)
            for a in (0,1):
                x=pair[a]
                other=pair[1-a][0][0] if j in wrong else x[0][0]
                sequence.append((t,x,other))
        rng.shuffle(sequence)
        yield sequence


def controls():
    result=[]
    names=NAMES[::2]
    for j,n in enumerate(names):
        a,b=n,names[(j+7)%len(names)]
        result.append(((HOLDOUT[0].format(a=a),a),(HOLDOUT[1].format(a=a,b=b),b),
             (c.PREFIX[j//6]+" "+TALK_TEST[j%6][0],TALK_TEST[j%6][1]),
             (c.PREFIX[j//6]+" "+c.NEG[j%6],"")))
    assert len(result)==c.N
    return result


def reserved():
    phrases={x for row in controls() for x,_ in row}
    for f in c.FORMS:
        for j in range(c.N):
            for s,o in c.DIRECTIONS:
                row=c.trial(f,j,s,o)
                phrases.update(row["setup"]+" "+v for v in row["ask"])
    return phrases|set(c.ASK_NAME)|{c.DISTRACT}


def frozen():
    return c.signature([c.lock(),BATCH,TICKS,STEPS,NAMES,BEGIN,NEED,TAKE,DO,END,FOLLOW,ASIDE,
              CHATS,STOPS,KEEP,CHANGE,controls()])


def generate(h,seed):
    assert seed in (1,2,3)
    tok=alphabet(h)
    blocked=reserved()
    for f in c.FORMS:
        for j in range(c.N):
            for k in range(4):
                panel=[c.trial(f,j,s,t) for s,t in c.DIRECTIONS]
                q=[tok(x["setup"]+" "+x["ask"][k]) for x in panel]
                assert all(Counter(v)==Counter(q[0]) for v in q) and len({tuple(x) for x in q})==4
    shape=(STEPS,BATCH,TICKS)
    data=np.zeros((2,*shape),dtype="<i4")
    y=np.full(shape,-100,dtype="<i4")
    tags=np.zeros(shape[:2],dtype=np.uint8)
    hashes=[]
    maximum=flips=turns=0
    for k,batch in enumerate(examples(seed)):
        assert len(batch)==BATCH
        hashes.append(c.signature(batch))
        for z,(task,dialogue,other) in enumerate(batch):
            assert other not in blocked and all(q not in blocked for q,_ in dialogue)
            prompt=dialogue[0][0]
            left=tok(prompt)
            right=tok(other)
            assert Counter(left)==Counter(right)
            flips+=int(left!=right)
            tags[k,z]=task
            ids=[0]
            target=[]
            for n,(q,a) in enumerate(dialogue):
                # Channel IDs are part of the text-only practice interface.
                ids.extend([1,*tok(q),3,2])
                answer=(tok(a) if a else [])+[3]
                target.extend([(len(ids)-1+u,w) for u,w in enumerate(answer)])
                ids.extend(answer)
                turns+=1
            maximum=max(maximum,len(ids)-1)
            assert len(ids)-1<=TICKS,(k,z,len(ids)-1)
            data[0,k,z,:len(ids)-1]=ids[:-1]
            ids[2:2+len(left)]=right
            data[1,k,z,:len(ids)-1]=ids[:-1]
            for t,w in target:
                y[k,z,t]=w
    hit=y!=-100
    assert np.array_equal(data[0][hit],data[1][hit]) and hit.any(2).all()
    assert np.array_equal(np.sort(data[0],axis=-1),np.sort(data[1],axis=-1))
    assert flips==6*STEPS
    info=dict(corpus=c.signature(hashes),account=[digest(z) for z in data],target=digest(y),kinds=digest(tags),
      distinct_test=len(blocked),exposed=STEPS*BATCH,turns=turns,longest=maximum,flipped=flips,
      supervised=int(hit.sum()),active=int(np.count_nonzero(data[0])),classes=np.bincount(tags.ravel()).tolist())
    return data,y,tags,info
