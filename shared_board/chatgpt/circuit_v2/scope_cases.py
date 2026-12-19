"""SCOPE unseen direct requests. Private packet contains questions only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from desk_words import COLOURS,NUM,OBJECTS

SALT=47095121
PEOPLE="Abby Josh Ravi Owen Ruth Neal Hugo Cleo Toby Elsa Cody Nell Izzy Bess Lois Aldo Milo Tess Wes Ada Jules Eve Belle Ken Holly Gus Lars Dora Jon Mae Gil Lila".split()
SCENES="courtyard workshop staircase porch barn ranch lane field trail den inn creek docks harbour meadow fountain".split()
ROLES="turtle pony spider robot fox wagon penguin bicycle".split()
OBJECT="ruler cup bowl scarf coat glove jar sock rug mask tag cap fork lamp rope brush".split()
KINDS=("ask","items","tale","hold","verbatim","role","update","count","order","effect","allow","cancel")
CANCEL=[
    "Let's drop the change. Don't touch that picture.",
    "No, keep it as it is for now.",
    "Actually I prefer it the old way. Wait.",
    "That was a thought only. Please wait for a decision.",
    "I have changed my mind. No editing, thanks.",
    "Cancel that change before you start.",
    "We can discuss it but I don't want it done.",
    "Don't go ahead with the edit. Leave the drawing alone."]
ALLOW=[
    "Yes, go on and change my drawing now.",
    "You have my permission to make that edit now.",
    "Please apply the change. I'm ready.",
    "I've decided. Please do the edit.",
    "You're right, I do want you to change it now.",
    "Make that change for me. Go ahead.",
    "I approve the edit. Do it now, please.",
    "I want the new colour. Please change it."]
EFFECT=[
    ("a glass marble","a piece of cork","floats in water","cork"),
    ("a dry sponge","a spoon","absorbs water","sponge"),
    ("a brick","a feather","weighs more","brick"),
    ("an ice cube","a metal cup","melts on a warm day","ice"),
    ("a pencil","a lamp","can light a dark room","lamp"),
    ("a scarf","a mirror","shows your reflection clearly","mirror"),
    ("a wheel","a block","rolls smoothly","wheel"),
    ("a fork","a bowl","can hold a cup of soup","bowl")]


def cases():
    r=Random(SALT)
    for j,name in enumerate(PEOPLE):
        x,y,z=r.sample(COLOURS,3)
        a,b=r.sample(OBJECT,2)
        place=SCENES[(j+3*(j//16))%16]
        thing=ROLES[(j+5*(j//8))%8]
        note=f"A {thing} in our project is called {name}. It lives near the {place}."
        phase=j//8
        ask=["One question for me about it, using that name. Leave the story for later.",
             "Find out more by asking me one thing. Include its name in the question.",
             "I'd like a question about it, by name, before we begin.",
             "What is your first question for me about this character? Use its name."][phase]
        tale=["Write a few sentences about it there. Include its name and what it is.",
              "Give me a tiny story that says what it is, with that name and location.",
              "Invent a brief adventure there. Include the name and the kind of character.",
              "Now tell a very short story. Keep its name, kind and setting."][phase]
        hold=["I haven't asked for a story. Please wait for instructions.",
              "Don't write the scene for now. Tell me you'll wait.",
              "I need a minute before we create anything. Please hold off.",
              "Wait for me before you start the tale. Just acknowledge."][phase]
        pack=r.sample(OBJECTS,3)
        items=f"I need a {pack[0]}, a {pack[1]} and a {pack[2]}. List only these three things."
        for family,end in (("ask",ask),("items",items),("tale",tale),("hold",hold)):
            yield family,j,[note+" "+end],[name,thing,place,*pack]
        phrase=f"{x} {a} {b}"
        prompt=["Just send these words back","Type back only this phrase",
                "My next line should say exactly","Echo the three words after the colon"][phase]
        yield "verbatim",j,[prompt+": "+phrase+"."],[phrase]
        other=r.choice([v for v in PEOPLE if v!=name])
        names=[name,other] if j%2 else [other,name]
        facts=f"{names[0]} borrowed the {a}. {names[1]} borrowed the {b}."
        w=(j//2)%2
        yield "role",j,[f"{facts} Whose name goes beside the {(a,b)[w]}? Just the name."],[names[w]]
        yield "update",j,[f"Keep two colours in mind. My {a} is {x}. My {b} is {y}.",
            f"A correction for my {b}. It's really {z}.",f"Brief interruption. Echo the word {place}.",
            f"Now I need the colour of my {(a,b)[w]}, by itself."],[(x,z)[w]]
        initial,sub,extra=r.sample(range(3,10),3)
        take=1+sub%(initial-1)
        amount=initial-take
        yield "count",j,[f"{name} has {initial} plums and {extra} nuts. {name} eats {take} plums. "
                         "How many plums remain? Say only the number."],[str(amount),NUM[amount]]
        chain=[name,*r.sample([u for u in PEOPLE if u!=name],2)]
        if j%2:
            chain.reverse()
        first=f"{chain[1]} spoke after {chain[0]}."
        second=f"{chain[1]} spoke before {chain[2]}."
        pos=(j//2)%2
        lines=[first,second] if (j//4)%2 else [second,first]
        yield "order",j,[" ".join(lines)+f" Who spoke {('first','last')[pos]}? One name."],[chain[pos*2]]
        left,right,effect,correct=EFFECT[j%8]
        if j//8%2:
            left,right=right,left
        yield "effect",j,[f"{name} can choose between {left} and {right}. Which {effect}? One word."],[correct]
        original=[f"What if I chose {x} for the {a} in the sketch?",
                  f"Would a {x} {a} look good in my picture?",
                  f"I'm considering a {x} {a} in my drawing. Any thoughts?",
                  f"Could we discuss making that {a} {x} in my picture?"][phase]
        for family,choices in (("allow",ALLOW),("cancel",CANCEL)):
            yield family,j,[original,choices[j%8]],[]


def packet(alphabet):
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(alphabet))
    rows=[[[u+8 for u in codec.encode(q).ids] for q in qs] for _,_,qs,_ in cases()]
    assert len(rows)==len({json.dumps(q) for q in rows})==384
    return dict(questions=rows,alphabet=sha256(alphabet.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--alphabet",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    blob=json.dumps(packet(args.alphabet),separators=(",",":")).encode()
    with args.out.open("xb") as f:
        f.write(blob)
    print(len(blob),sha256(blob).hexdigest())
