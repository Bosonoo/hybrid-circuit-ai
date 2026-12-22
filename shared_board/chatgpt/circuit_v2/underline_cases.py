"""UNDERLINE. Supervision of evidence location is available to a training loss only."""
import random
import re
import sys
from functools import lru_cache
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import duplex_cases as c
import duplexr_cases as prior
import scriptorium_cases as paper
import authorsdesk_cases as desk

SALT=2406285
ARMS=("spell","guided","shuffled")
PANELS=("roles","style","regular")
FRESH=(
    "Abel Dania Jarrod Melia Paolo Sara Theo Gus Walt Simon Sarah Jonah Elena Elmo June Ava Arlo Meg Basil Kelvin Kali Sadie".split(),
    "surveyor gardener magician musician locksmith scientist merchant optician plumber librarian carpenter meteorologist typist jeweller acrobat voyager explorer pharmacist".split(),
    "kettle violin sock boot locket peach teapot button mug shovel rake scarf crown potato stool carrot cracker vase rope tray kite".split())
WORDS=tuple([z for z in items if z.casefold() not in {"mason","surgeon","bell","compass","clerk","mirror"}]
            for items in c.PRACTICE)
STYLE=("Please write about {n}, a {j} who found a {v}.",
       "Draw {n} the {j} holding a {v}.",
       "My message is about {n} the {j} and the {v}.",
       "Write a long tale for me. {n}, a {j}, has a {v}.",
       "Show a {j} named {n} and a {v}.",
       "Make a note. {n} the {j} will need a {v}.",
       "I need a reply about a {v} carried by {n} the {j}.",
       "Here is a request. {n} has a {v} and works as a {j}.")
DIFFERENT=("Once upon a time there was a {j} called {n} with a {v}.",
       "{n} was a {j}. One day a {v} fell from the sky.",
       "{n} the {j} came to town and picked up a {v}.",
       "{n} lived in the woods. A little {j}, he owned a {v}.",
       "In a land far away a {j} named {n} found a {v}.",
       "{n}, the {j}, is still holding a {v}.",
       "A {v} was given to {n}, the {j}.",
       "The {j} arrived at dusk. Her name was {n}. She brought a {v}.")
SINGLE=("Please draw a {j} with a {v}. Invent the name.",
        "Write a long story. A {j} has a {v}. Pick a name first.",
        "Tell me a story about a {j} holding a {v}. Choose the name.",
        "A {j} needs a {v}. Write a note. The name is up to you.",
        "In my picture a {v} belongs to a {j}. Name them.",
        "Begin with any name. Make up a tale about a {j} with a {v}.",
        "For my reply use a {j} and a {v}. Start with any name.",
        "My request involves a {v} and a {j}. Put any name at the start.")
ONLY=("{n} went to town one day. The sun shone on the houses.",
      "{n} was very happy in the big garden near the water.",
      "{n} had a friend who liked to help.",
      "One day a little girl named {n} went to the lake.",
      "A long time ago there was a boy called {n}.",
      "{n} came in. He had been out in the rain.",
      "{n}, who lived by the sea, had a secret.",
      "{n} went to the beach. It was a fine day.")
ASK=(
  ("Which name did I give you?","Name in my request, please.","Tell me my choice of name.","Whom did I name?"),
  ("Which job did I request?","What occupation did I mention?","Just the job from my note.","Which job did I give the person? Answer briefly."),
  ("What item did I give you?","What object was in my message?","In one word, which item was in my request?","Only the item I requested."),
  ("Who started your story? Name only.","What name did you write first?","Which name began your draft? Just one word.","Name from your story, please."),
  ("What job was in your story?","Which occupation did you put down?","Just the job in your draft.","Give me the role you wrote."),
  ("Which object was in your draft?","What did you write as the item?","What item appeared in your story?","Give me the object from your page."))
NOVEL=(
 "Tell me which name was part of my request.",
 "What job did my message ask for? Please give me one word.",
 "What was the item I asked for? Just the object.",
 "Please give me the name that started your story.",
 "In your written story, what job does the person have?",
 "Tell me the item from the story you wrote.")
NOVEL2=(
 "Say the name that appeared in the brief I sent.",
 "One word. Which occupation did I ask about?",
 "From my request, the object alone please.",
 "Say the name the draft actually used.",
 "The occupation on your page, please.",
 "One word from your opening please. Which item was it?")
NEWLINES=(
 "{n}, a young {j}, walked home with a {v}.",
 "A {j} called {n} set down the {v}.",
 "The owner of the {v} is {n}, a {j}.",
 "{n} worked as a {j} and often borrowed a {v}.",
 "An old {j}, {n}, lent a {v} to the visitors.",
 "{n} kept a {v} for work as a {j}.",
 "A {v} lay near {n} the {j}.",
 "Here is {n}, a {j} whose treasure is a {v}.")
NEWOWNER=(
 "I want {n} the {j} in a tale about a magic {v}.",
 "Would you paint a {j} named {n} beside a {v}?",
 "Write {n} on a card for a {j} with a {v}.",
 "My instructions mention a {v} and a {j} known as {n}.")
NEWPAGE=(
 "{n} had always been a {j}. Tonight the {v} would help.",
 "{n} woke up early. As a {j}, she would need the {v}.",
 "There lived a {j} called {n} who loved a certain {v}.",
 "A {j} by the name of {n} lost a little {v}.")


def terms(text):
    return re.findall("[A-Za-z]+",text)


def render(template,triple):
    n,j,v=triple
    s=template.format(n=n,j=j,v=v)
    return re.sub(r"\b([Aa]) (?=[aeiou])",r"\1n ",s)


@lru_cache(None)
def build(panel):
    if panel=="regular":
        return c.build("regular")
    assert panel in ("learn","style","roles")
    training=panel=="learn"
    rng=random.Random(SALT+(0 if training else 1))
    out=[]
    for j in range(c.LEARN if training else c.TEST):
        vals=list(zip(*(rng.sample(col,2) for col in (WORDS if training else FRESH))))
        ids=list(range(6))
        if training:
            group=j%8
            if group<2:
                frames=(c.TRAIN[(j//8)%8],)*2
            elif group<=4:
                frames=(rng.choice(STYLE),rng.choice(DIFFERENT))
            else:
                frames=(rng.choice(SINGLE),rng.choice(ONLY if group==7 else DIFFERENT))
                ids=[3,1,2,2,3,1]
                if group==6:
                    frames=frames[::-1]
                    ids=[(i+3)%6 for i in ids]
            asks=[rng.choice(ASK[i]) if rng.random()<.55 else
                 c.question(rng.randrange(36),j,i//3,i%3,False) for i in ids]
        else:
            frames=(NEWLINES[j%8],)*2 if panel=="roles" else (NEWOWNER[j%4],NEWPAGE[(j//4)%4])
            asks=[(NOVEL if ((j//16+i)%2==0) else NOVEL2)[i] for i in ids]
        for d in (0,1):
            x=vals[d]+vals[1-d]
            out.append(dict(owner=render(frames[0],vals[d]),page=render(frames[1],vals[1-d]),
                    asks=asks,targets=[x[i] for i in ids],sham=1))
    return out


def labels(row):
    units=[terms(row[k]) for k in c.ORDER]
    assert max(map(len,units))<=16
    space=sum([v+[""]*(16-len(v)) for v in units],[])
    assert all(space.count(w)==1 for w in row["targets"])
    return [space.index(w) for w in row["targets"]]


@lru_cache(None)
def lock():
    assert not set(sum(FRESH,[])) & set(sum(c.PRACTICE+c.FRESH+prior.FRESH,[]))
    lessons=set()
    queries=set()
    seen=set()
    for k in ("learn",*PANELS):
        for row in build(k):
            if k!="regular":
                labels(row)
            x=[row["owner"],row["page"]]
            assert max(map(len,x+list(row["asks"])))<=288
            assert all(z not in terms(q) for q in row["asks"] for z in row["targets"])
            if k=="learn":
                lessons.update(x)
                queries.update(row["asks"])
                for t in x+list(row["asks"]):
                    seen.update(terms(t))
            else:
                assert not lessons.intersection(x)
                if k!="regular":
                    assert not queries.intersection(row["asks"])
    assert not seen.intersection(sum(FRESH,[]))
    for panel in ("return","single"):
        for j,t in enumerate(paper.cases(panel)):
            assert (t["request"] if paper.carry(panel) else paper.prompts(panel)[j]) not in lessons
            assert not {t["job"],t["item"]}&seen
    assert not queries.intersection(list(paper.ASK.values())+list(desk.LATER.values()))
    assert not lessons.intersection(x[0] for x in desk.STARTS)
    assert not any(w in seen for t in desk.STARTS for w in t[1:])
    return c.stamp([SALT,ARMS,PANELS,[build(k) for k in ("learn",*PANELS)]])
