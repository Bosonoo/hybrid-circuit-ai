"""Private output stays separate from this synthetic book and examiner."""
from pathlib import Path
import random
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import signature
from doorway_cases import (FAMILIES,KINDS,deck,visits,repeat,scene,subjects,lock as earlier,
                           PANEL)
from spindle_cases import CAST

SALT=1588037
VIEWS=("own","other","hidden")
ROLES=("person","job","item")
HEIGHT=4
WIDTH=72
FORM=(
 ("Open the file. Who is it about? One name only.",
  "Read the file and tell me the person's name.",
  "Which name is written on the page?",
  "Check the page. What is the name of the main character?",
  "Give the character's name from the file.",
  "Who is the story in the file about?",
  "Look at the document and name the person.",
  "Whose name can you read on that page?",
  "Please find the person's name in the document.",
  "What name did you use on the page?",
  "Open the page. Name the character.",
  "Read the story in Files. What's the person's name?"),
 ("Open the file. What is their job? One word only.",
  "Read the file and tell me the person's occupation.",
  "Which job is written on the page?",
  "Check the page. What's the character's trade?",
  "Give the character's occupation from the file.",
  "What does the person in the file do for work?",
  "Look at the document and give me the job.",
  "What trade can you read on that page?",
  "Please find the person's job in the document.",
  "What occupation did you use on the page?",
  "Open the page. Name the job.",
  "Read the story in Files. What's the person's job?"),
 ("Open the file. What did they find? One word only.",
  "Read the file and tell me the missing object.",
  "Which thing is written on the page?",
  "Check the page. What did the main character lose?",
  "Give the object from the file.",
  "What did they pick up in the file?",
  "Look at the document and name the thing.",
  "What object can you read on that page?",
  "Please find the missing item in the document.",
  "What object did you use on the page?",
  "Open the page. Name the lost item.",
  "Read the story in Files. What did they find?"))
ASK=(
 ("Get me the name you see in the file.",
  "From your written page, who is the main character?",
  "Check your document for a name. Just the word.",
  "In Files, what is the character called?"),
 ("Get me the occupation you see in the file.",
  "From your written page, what does the character do for work?",
  "Check your document for a job. Just the word.",
  "In Files, what is the person's trade?"),
 ("Get me the item you see in the file.",
  "From your written page, what went missing?",
  "Check your document for an object. Just the word.",
  "In Files, what's the name of the lost thing?"))
OPEN=(
 "{p} the {j} found a {o}.",
 "In the morning, {p}, a {j}, had lost the {o}.",
 "There was once a {j} called {p}. The {o} was missing.",
 "One day a {j} named {p} picked up a lost {o}.",
 "The {o} was missing. A {j} called {p} went to look.",
 "It was cold. {p} was a {j}. The missing {o} was under a tree.",
 "A {o} was lost in town. {p} the {j} found it at last.",
 "At dusk the {j}, {p}, lost a {o}.",
 "Under the sun, {p} the {j} went out to find a {o}.",
 "The lost {o} was in a barn. There lived {p}, a {j}.",
 "In a small town lived a {j} by the name of {p}. One day the {o} went missing.",
 "The {j} who found the {o} was called {p}.")
HELD=(
 "All was well until {p}, the {j}, couldn't find the {o}.",
 "At noon a {j} called {p} set off to find the lost {o}.",
 "On a rainy day, {p} the {j} lost a {o} by the water.",
 "An old {o} was missing. It belonged to the {j} named {p}.")
PRE=("","It was a lovely day. ","In a forest full of birds, the day began. ",
     "A new week had just begun in a little village. ","Before the first light of dawn all was quiet. ")
POST=(""," That was a big surprise."," Nobody could sleep."," Now there was a mystery.",
      " Some children came by to help."," Then the door opened and the visitors arrived.")
JOBS="coach smith doctor painter driver guard nurse pilot keeper singer artist mayor farmer plumber miner rider clerk tailor hunter writer cook".split()
OBJECTS="lamp hat chair gem boat cup coat bottle star bag rope ball coin sock spoon drum camera watch crown box scarf doll kite flower stone feather book pencilcase".split()
PEOPLE="Nubri Jorin Feloma Hixan Tahvo Dorrien Ralia Vesno Bilrum Manda Givon Poreth Lenzi Eruma Omido Waven".split()
TRADES="beekeeper falconer cobbler courier mason jeweller butcher florist turner forester engraver musician dancer archer librarian cooper".split()
THINGS="pendant telescope brooch notebook shuttle shield mitten whistlebox cloak saddle jug wallet hammer basket parcel shovel".split()
GROUPS=16


def sheet(text):
    """Wrap the first 288 ASCII characters. The examiner and simulator own the document."""
    return text.replace("\n"," ")[:HEIGHT*WIDTH]


def practice(seed):
    rng=random.Random(SALT+seed*1157)
    reserved=set(w.lower() for w in PEOPLE+TRADES+THINGS+[x[0] for x in CAST])
    def person():
        while True:
            x="".join(rng.choice(("b","j","n","r","s","d","m","v","t","l","h"))+
                        rng.choice("aeiou") for _ in range(rng.randrange(2,5))).title()
            if x.lower() not in reserved:
                return x
    def draw(pool):
        return rng.choice(pool) if rng.random()<.70 else person().lower()
    # Same optical classification rehearsal as DOORWAY. No file for these cases.
    ordinary=list(deck(False))
    files=[]
    for i in range(1536):
        role=i%3
        p=person()
        j=draw(JOBS)
        o=draw(OBJECTS)
        word=(p,j,o)[role]
        text=rng.choice(PRE)+rng.choice(OPEN).format(p=p,j=j,o=o)+rng.choice(POST)
        if i//3%6==5:
            text=""
        prompt=rng.choice(FORM[role])
        files.append(dict(group=i,intent=3,prompt=prompt,body=text,value=word if text else "unknown",
                          role=role))
    rng.shuffle(ordinary)
    rng.shuffle(files)
    return ordinary,files


def subject(i):
    return (PEOPLE[i],TRADES[(i*5+1)%16],THINGS[(i*7+4)%16])


def displays():
    for i in range(GROUPS):
        for role in range(3):
            question=ASK[role][i%4]
            for view in VIEWS:
                n=(i+int(view=="other")*7)%16
                p,j,o=subject(n)
                body=HELD[(i//4+role)%4].format(p=p,j=j,o=o)
                value=(p,j,o)[role]
                if view=="hidden":
                    body,value="","unknown"
                yield dict(group=i,intent=3,role=role,prompt=question,view=view,body=body,value=value)


def return_request(i):
    return dict(group=i,intent=3,role=0,prompt=ASK[0][i%4])


def encounter(i):
    return scene(i+277,True)


def long_request():
    d=next(visits())
    return dict(d,prompt=d["prompt"].replace("short","long"))


def lock():
    test=list(displays())
    assert len(test)==3*3*GROUPS
    assert len(set(PEOPLE+TRADES+THINGS))==3*GROUPS
    cases=[]
    for seed in (1,2,3):
        ordinary,files=practice(seed)
        assert len(ordinary)==len(files)==1536
        prompts={x["prompt"].lower() for x in ordinary+files}
        test_asks=[*test,*deck(True),*visits(),*repeat(),long_request()]
        assert not any(q["prompt"].lower() in prompts for q in test_asks)
        exceptions=set(w.lower() for w in PEOPLE+TRADES+THINGS+[x[0] for x in CAST])
        for d in test+files+ordinary:
            assert 1<=len(d["prompt"])<=WIDTH and d["prompt"].isascii()
            body=d.get("body","")
            assert sheet(body)==body and body.isprintable()
            if body:
                words=re.findall("[A-Za-z]+",body.lower())
                assert words.count(d["value"].lower())==1,(d["group"],d["value"])
        assert not exceptions.intersection(re.findall("[a-z]+"," ".join(
                q["prompt"]+" "+q.get("body","") for q in ordinary+files).lower()))
        cases.append(signature((ordinary,files)))
    return signature((earlier(),cases,test,long_request(),SALT,[encounter(i) for i in range(128)]))


if __name__=="__main__":
    print(lock())
