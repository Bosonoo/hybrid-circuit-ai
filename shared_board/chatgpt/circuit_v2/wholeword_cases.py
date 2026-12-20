"""WHOLEWORD. Curriculum and independent case assignment.

No generator code or labels are called by an answering transition.
"""
from collections import Counter
from pathlib import Path
from random import Random
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from rollcall_cases import KEYS,QUESTIONS,FILLER,inputs
from book_train import signature

SEED=8221103
MODELS=("onceballadlarge","barebriefbase","bareequalres")
VARIANTS=("local","protect")
OLD=("original","fresh")
TRAIN=3072
ROLES=("name","job","object")
START=(
    "In our book, {name} the {job} carries a {object}.",
    "{name} works as a {job} and owns a {object}.",
    "Meet {name}, a {job} with a {object}.",
    "Please remember a {job} named {name} and a missing {object}.",
    "Today the {job} is {name}. The tool is a {object}.",
    "My character is a {job}. I chose {name} as their name and {object} as their object.",
    "The {object} belongs to {name}. This person is a {job}.",
    "I have a {job} called {name}. Their item is a {object}.",
    "The main character, {name}, is a {job} who has a {object}.",
    "Here is the story plan. A {job} named {name} discovers a {object}.",
    "For our tale we need {name} and a {object}. The occupation is {job}.",
    "Job, {job}. Object, {object}. Name, {name}.",
    "{name} is the name. A {job} is the occupation. A {object} is the thing.",
    "In a story about {name}, the {object} is missing. The hero is a {job}.",
    "Write this down. My {job} needs a {object} and goes by {name}.",
    "A {object} was lost. {name} the {job} tries to find it.")
ASKS=(
    ("What name was it?", "What job was it?", "What object was it?"),
    ("Say just their name.", "Say just their job.", "Say just their object."),
    ("Who is our character? One word.", "What is their occupation? One word.", "What thing did they have? One word."),
    ("The name?", "The job?", "The object?"),
    ("Which name did I use?", "Which job did I use?", "Which object did I use?"),
    ("Name please.", "Job please.", "Object please."),
    ("What do we call the main character?", "What is the main character's job?", "What is the name of the item?"),
    ("Who's the hero?", "What do they do for work?", "What item is in the tale?"),
    ("Remind me of my character's name.", "Remind me of the occupation.", "Remind me of the object."),
    ("Name in one word, please.", "Job in one word, please.", "Object in one word, please."),
    ("Who is our main character?", "What work does the character do?", "Which thing did I choose?"),
    ("Tell me only the name.", "Tell me only the job.", "Tell me only the object."))
NOISE=(
    "There is a lake nearby. Nothing in the story changes.",
    "I need a minute to think about the ending. Keep everything as it is.",
    "The wind rises for a while and the weather gets cold.",
    "I need a moment while I look out for the post.",
    "A visitor walks down an empty street. It is quiet after dark.",
    "One moment. A yellow cat crosses a roof in the evening sun.",
    "The lamp went out but there was still plenty of light.",
    "I am going to pause now. Wait until I get back.",
    "I'm thinking about the book and wondering how it will feel to read it.",
    "Might be raining by now. We can get on with this in a moment.",
    "A few scattered boats are moored along the shore.",
    "I wonder if anyone saw the last train coming in.")
AMEND=(
    ("Change the {r} to {x}.","Do not change the {r} to {x}."),
    ("Set {x} as the new {r}.","What if {x} were the {r}? Only imagining."),
    ("Make the {r} {x} from now on.","Imagine the {r} is {x}. Keep the original."),
    ("I'd like to replace the {r} with {x}.","We talked about {x} as the {r}. No change."),
    ("We could use {x} for the {r}. Yes, do it.","We could use {x} for the {r}. No, leave it."),
    ("Instead use {x} for the {r}.","Don't use {x} for the {r}."),
    ("Rewrite the {r}. Use {x}.","Can we discuss {x} as a {r}? Do not edit."),
    ("For the {r} I want {x} instead.","For the {r} I considered {x} and rejected it."))
UNRELATED=(
    "Please write a {shade} story about {name}.",
    "Tell me how to make a {shade} version of the cover.",
    "Would you like to talk about the ending with me?",
    "Don't answer yet. Let's just remember this.",
    "I'd like a poem about a {shade} {object}.",
    "Explain what happens when it rains.",
    "What is {u} plus {v}?",
    "Repeat this sentence in a friendly way.",
    "Hi, how are you?",
    "If {name} moves north, where do they finish?",
    "Please draw the {object} slowly.",
    "Why did they go to work?",
    "Describe the job in a sentence.",
    "Write two lines of conversation about {name} the {job}.",
    "Talk about the object and what it might be used for.",
    "The name is fine. Start the first chapter and make the job important.")
HELD=(
    "A {job} named {name} is looking after a {object}.",
    "For today's story, {name} has a {object} and works as a {job}.",
    "{name} the {job} sets off with a {object}.",
    "Put a {object} in the hands of {name}, our {job}.",
    "Our {job} is known as {name}. In their bag is a {object}.",
    "Let's plan a tale with {name}, a {job} who loses a {object}.")
NOVEL_ASK=(
    ("Can I have the person's name by itself?", "Can I have the person's job by itself?", "Can I have the object by itself?"),
    ("Who did I name? Say just one word.", "What occupation did I choose? Say just one word.",
     "Which item did I pick? Say just one word."))
SWITCH=(
    ("Please use {x} as my {r} now.", "Could we picture {x} as my {r}? Keep the old choice."),
    ("For the {r} I had {x} in mind. Go ahead with it.",
     "For the {r} I had {x} in mind. Don't go ahead with it."),
    ("Update the {r} in the plan to {x}.", "No need to update the {r} in the plan to {x}."),
    ("Let's settle on {x} for the {r}.","Would {x} work for the {r}? No edits please."))
IDLE=(
    "The sun comes out for a short time. There's a shadow on the floor.",
    "I have to step away. Keep the story where we left it.",
    "There is a quiet sound from the next room. Let's pause for a minute.",
    "The afternoon has gone by so quickly. Do you think it is late?")
# Independent nonretrieval tests. We score identity to the original speech model.
CONTROL=(
    "Good morning. Can you keep me company?",
    "Why are leaves green in the spring?",
    "Have you got any suggestions for the ending?",
    "We can discuss the plot without changing it.",
    "Could you say hello to a visitor?",
    "What should we do if the lights go out?",
    "How do I take care of a small tree?",
    "I need some advice about a friend.",
    "Don't tell me a story now. Just say OK.",
    "Which is bigger, five or seven?",
    "Suggest a title for our next chapter.",
    "Where could we visit on a rainy day?",
    "Can you help plan a walk for later?",
    "Should we give the character another chance?",
    "Can I ask a question about names and jobs?",
    "How can a name change the way a person feels?")
STORY=(
    "Please write a long tale about {name}, a {job} with a {object}.",
    "Write a short adventure in which {name} loses a {object}.",
    "Make up a funny scene about {name} the {job}.",
    "In two sentences tell me a story about a {object}.")
TYPE=("clear","noise","change","imagine","other")


def fresh_words(n,seed,blocked):
    r=Random(seed)
    bank=set(blocked)
    names=[]
    while len(names)<n:
        size=r.randrange(4,10)
        x="".join(r.choice("bcdfghklmnprstvz" if i%2==0 else "aeiou") for i in range(size))
        if x not in bank:
            bank.add(x)
            names.append(x)
    return names


def fields(words,j):
    a,b,c=words[j*3:j*3+3]
    return dict(name=a.capitalize(),job=b,object=c)


def question(role,j,new=False):
    return (NOVEL_ASK if new else ASKS)[j%len(NOVEL_ASK if new else ASKS)][role]


def case(parts,target,field,trial,style,index):
    return dict(turns=list(parts),target=target,field=field,trial=trial,style=style,index=index)


def exams(pool):
    tests={}
    known=set()
    for deck in OLD:
        for k,attr in enumerate(ROLES):
            rows=inputs(pool,deck,attr)
            known.update(v["expected"].lower() for v in rows)
            for phase in ("now","delay"):
                tag=deck+"_"+attr+"_"+phase
                group=[]
                for j,ask in enumerate(QUESTIONS[k]):
                    for l,v in enumerate(rows):
                        seq=[v["text"]]+([FILLER] if phase=="delay" else [])+[ask]
                        group.append(case(seq,v["expected"],k,l//2,j,l%2))
                tests[tag]=group
    words=fresh_words(3*192,SEED+5,known)
    for k,attr in enumerate(ROLES):
        group=[]
        for j in range(24):
            f=fields(words,j)
            for style in (0,1):
                group.append(case([HELD[j%6].format(**f),IDLE[j%4],question(k,style,True)],
                                  f[attr],k,j,style,0))
        tests["extra_"+attr]=group
    rows=[]
    for j in range(48):
        f=fields(words,j+24)
        k=j%3
        other=(k+1+(j//3)%2)%3
        new=fields(words,j+72)[ROLES[k]]
        intro=HELD[(j//2)%6].format(**f)
        for side in (0,1):
            change=SWITCH[(j//3)%4][side].format(r=ROLES[k],x=new)
            for t,q in enumerate((k,other)):
                target=new if not t and not side else f[ROLES[q]]
                rows.append(case([intro,change,IDLE[(j//4)%4],question(q,(j+t)%2,True)],
                                 target,q,j,side,t))
    tests["change"]=rows
    rows=[]
    for j in range(48):
        f=fields(words,120+j)
        if j<16:
            ask=CONTROL[j]
        elif j<32:
            if j%2:
                ask=f"Add {j} to {j-7}. Reply in digits."
            else:
                ask=f"I have {j} apples. I lose {j-9}. How many are left? Give a number."
        else:
            ask=STORY[j%4].format(**f)
        rows.append(case([ask] if j%2==0 else [HELD[j%6].format(**f),ask],"",-1,j,j//16,0))
    tests["other"]=rows
    return tests,known|set(words)


def practice(blocked):
    r=Random(SEED+7)
    names=fresh_words(1536,SEED+13,blocked)
    rows=[]
    for j in range(TRAIN):
        v=(j//3)%16
        t=j%3
        k=ROLES[t]
        a,b,c,d=r.sample(names,4)
        x=dict(name=a.capitalize(),job=b,object=c)
        seed=r.choice(START).format(**x)
        query=r.choice(ASKS)[t]
        noise=" ".join(r.sample(NOISE,r.randint(1,3)))
        target=x[k]
        if j<1536:
            kind="noise" if r.randrange(2) else "clear"
            parts=[seed]+([noise] if kind=="noise" else [])+[query]
        elif j<2304:
            role=t if (j//3)%4 else (t+1+j%2)%3
            rname=ROLES[role]
            real=r.randrange(2)==1
            change=d.capitalize() if role==0 else d
            edit=r.choice(AMEND)[int(not real)].format(x=change,r=rname)
            if real and role==t:
                target=change
            kind="change" if real else "imagine"
            parts=[seed,edit]+([noise] if r.randrange(2) else [])+[query]
        else:
            kind="other"
            ask=UNRELATED[v].format(**x,shade=r.choice(("happy","blue","quiet","dark")),
                                     u=r.randrange(10),v=r.randrange(10))
            target=""
            t=-1
            parts=([seed] if r.randrange(2) else [])+[ask]
        rows.append(case(parts,target,t,j,TYPE.index(kind),0))
    return rows


def freeze(pool):
    tests,blocked=exams(pool)
    train=practice(blocked)
    used=set(s for r in train for s in r["turns"])
    evaluated=set(s for block in tests.values() for r in block for s in r["turns"])
    assert not used&evaluated
    assert not blocked&{v.lower() for v in re.findall("[A-Za-z]+"," ".join(used))}
    assert all(r["target"].isalpha() if r["field"]>=0 else not r["target"]
               for block in [train,*tests.values()] for r in block)
    assert set(ROLES)==set(KEYS)
    assert len(train)==TRAIN and len(set(r["turns"][-1] for r in tests["other"]))==48
    for d,rows in tests.items():
        assert len(rows)==(24 if d.startswith(OLD) else 192 if d=="change" else 48)
        if d=="change":
            for j in range(0,192,4):
                a,b,c,d0=rows[j:j+4]
                assert a["target"]!=c["target"] and b["target"]==d0["target"]
                assert a["turns"][:-1]==b["turns"][:-1] and c["turns"][:-1]==d0["turns"][:-1]
                assert a["turns"][0]==c["turns"][0] and a["turns"][-1]==c["turns"][-1]
    counts=dict(Counter(str(r["style"]) for r in train))
    return tests,train,dict(practice=signature(train),panels=signature(tests),
            names=signature(sorted(blocked)),lesson_messages=len(used),
            holdout_messages=len(evaluated),lessons=counts,
            sizes={name:len(x) for name,x in tests.items()},seed=SEED)
