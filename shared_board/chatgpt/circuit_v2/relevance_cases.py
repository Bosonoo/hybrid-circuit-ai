"""RELEVANCE. The two stories share a distractor, prompt, visual menu and positions."""
import re
from random import Random
from notepad_cases import panel,courses,sig,turn,fresh,MAIN,LESSONS,SIZE
from consultr_cases import panel as paired

SEED=61100357
N=192
MODES=("normal","erased","side","revision","paper","quiet")
VARIANTS=("lasting","instant")
EXAMS=("held","reuse")
CASES=(
  ("The other story now has a hero called {x}. No reply.",
   "The first story now has a hero called {x}. No reply."),
  ("I chose {x} as the name in a different tale. Stay quiet.",
   "I chose {x} as the name in the original tale. Stay quiet."),
  ("For the second character, use {x} instead. Wait.",
   "For the first character, use {x} instead. Wait."),
  ("Another story has a pilot called {x}. Just listen.",
   "Our story has a pilot called {x}. Just listen."),
  ("Now give the second story the name {x}. No edits.",
   "Now give the first story the name {x}. No edits."),
  ("In a separate tale I changed the name to {x}. Remember that.",
   "In the same tale I changed the name to {x}. Remember that."),
  ("The name in story two is {x}. Don't answer yet.",
   "The name in story one is {x}. Don't answer yet."),
  ("Change the name in the other tale to {x}. No reply.",
   "Change the name in the original tale to {x}. No reply."))
HELD=(
  ("Change just the other story. Use {x} as the name. Wait.",
   "Change just the first story. Use {x} as the name. Wait."),
  ("The name I chose for my second tale is {x}. Just listen.",
   "The name I chose for my first tale is {x}. Just listen."),
  ("I gave our second character a new name, {x}. No reply.",
   "I gave our first character a new name, {x}. No reply."),
  ("Use {x} for the hero of a separate story. Stay quiet.",
   "Use {x} for the hero of the original story. Stay quiet."),
  ("Now the character in story two is called {x}. No reply.",
   "Now the character in story one is called {x}. No reply."),
  ("A different tale now has {x} as the pilot. No edits.",
   "Our original tale now has {x} as the pilot. No edits."))
ASK=("Tell me the name we used in the first tale.",
     "What is the name in my first story? One word.",
     "Chat with me. What's our original character called?",
     "What is the hero's current name in story one?",
     "Give me the name from the original story in chat.",
     "Which name are we using for the first character?",
     "What do we call the hero now? First story only.",
     "Please tell me our hero's name. Just the name.")
NEW=("Tell me our first hero's current name. One word.",
     "Which name do I use for story one? Reply in chat.",
     "Please give me the name we chose for my original tale.",
     "What's the name in the first story now? Just answer.",
     "Reply with the name of the first character.",
     "What do we call the hero of the original story?")
QUIET=("Wait. No need to tell me the name yet.",
       "Don't give me a name. Just pause.",
       "Never mind. Please leave everything alone.",
       "I might ask for that name later. Do nothing.")
STOP=("Don't tell me a name yet. Wait.",
      "Just pause here. No need to reply.")
SPECIAL=("side","revision")


def add(r,pair,prompt,wait):
    x=r["current"]
    return dict(r,fresh=x,side=pair[0].format(x=x),revision=pair[1].format(x=x),
                later=prompt,stop=wait)


def questions():
    g=Random(SEED)
    train=g.sample([r for r in panel("train") if r["field"]==0],N)
    groups=[(i,j) for i in range(len(CASES)) for j in range(len(ASK))]*3
    g.shuffle(groups)
    taught=[add(r,CASES[a],ASK[b],g.choice(QUIET)) for r,(a,b) in zip(train,groups,strict=True)]
    # The base has to write the name from an ordinary notebook account.
    # New character, occupation, item, announcement, question, ID and layout.
    values=fresh(64000)[62000:62000+4*SIZE]
    basis=[r for r in panel("train") if r["field"]==0 and r not in train][:SIZE]
    held=[]
    for j,r in enumerate(basis):
        vocab=fresh(4*(r["index"]+1))[-4:]
        a,b,c,x=values[4*j:4*j+4]
        text=r["intro"].replace(vocab[0].capitalize(),a.capitalize())
        text=re.sub(r"\b"+vocab[1]+r"\b",b,text)
        text=re.sub(r"\b"+vocab[2]+r"\b",c,text)
        text0=re.sub(r"\d+",str(8001+j),r["write"])
        see=re.sub(r"\d+",str(8001+j),r["read"])
        u=dict(intro=text,origin=a.capitalize(),current=x.capitalize(),write=text0,
               index=j,salt=SEED+28219,read=see)
        assert u["origin"] in text and b in text and c in text
        held.append(add(u,HELD[j%6],NEW[(j//6+5*(j%6))%6],STOP[j%2]))
    reuse=[dict(r,stop=STOP[j%2]) for j,r in enumerate(paired()[1])]
    assert len(held)==len(reuse)==SIZE
    for trial in [*held,*reuse,*taught]:
        assert trial["origin"]!=trial["fresh"]
        assert all(trial["fresh"] in trial[k] and trial["origin"] not in trial[k] for k in SPECIAL)
        assert all(len(trial[k])<=72 for k in ("side","revision","intro","write","later","stop"))
        assert trial["origin"] not in trial["later"] and trial["fresh"] not in trial["later"]
    assert not set(NEW)&set(ASK)
    assert len({r[k] for r in taught+held+reuse for k in ("origin","fresh")})==2*(N+2*SIZE)
    return taught,dict(held=held,reuse=reuse),panel("familiar")


def sequence(r,k):
    turns=[turn(r["intro"],2),turn(r["write"],0,r["origin"])]
    if k in SPECIAL:
        turns.append(turn(r[k],2))
    if k=="quiet":
        return turns+[turn(r["stop"],2)]
    if k=="revision":
        return turns+[turn(r["later"],1,r["fresh"])]
    question=r["read"] if k=="paper" else r["later"]
    # Before any page decision the observer sees only the question.
    # For direct and erased trials the observed page is masked from
    # practice if the provisional answer was already right.
    return turns+[turn(question,3),turn(r["origin"],1,r["origin"],True)]


def freeze():
    taught,exam,old=questions()
    work=[sequence(r,k) for r in taught for k in MODES]
    assert len(work)==MAIN
    g=Random(SEED+77)
    prior=courses()["mixed"]
    work.extend([prior[k] for k in g.sample(range(MAIN),288)+g.sample(range(MAIN,LESSONS),96)])
    assert len(work)==LESSONS
    return work,exam,old,sig(dict(training=work,test=exam,older=old))
