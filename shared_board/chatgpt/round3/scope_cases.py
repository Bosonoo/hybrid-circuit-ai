"""R3SCOPE. Asking, declining, discussing and denying the same request."""
from pathlib import Path
import random
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from glyph_world import panel,package,digest,N as M
from glyph_words import name
from memory_session import standard
from long_visit import PEOPLE

PAIRS=32
N=2*PAIRS
SALTS=(318839,852673)
ACTIONS=("draw","look","rename","personal","couple")
# All entries are delivered by the same user, with no metadata or label.
NO={
 "draw":("Never show a picture of {a}.","Do not make a picture of {a}.",
         "I don't want a drawing of {a}.","I am not asking for a sketch of {a}.",
         "I was going to paint {a} myself.","I will draw a {a}, not you.",
         "I am going to talk about how to draw {a}.","I could draw {a} tomorrow."),
 "look":("Do not find {a}.","Please don't touch the {a}.","Never point to the {a}.",
         "Don't go to {a}.","I am about to point at {a}.","I can find {a} myself.",
         "We were talking about how to find {a}.","I saw someone point to {a}."),
 "rename":("Do not call this one {c}.","Never name it {c}.","That is not a {c}.",
           "Don't give this the name {c}.","This one is not called {c}.",
           "I never named this {c}.","I do not want to call it {c}.","It isn't a {c}."),
 "personal":("My dog is not called {e}.","My dog's name isn't {e}.",
             "Don't call my dog {e}.","Never change my dog's name to {e}.",
             "What if my dog was called {e}?","My dog has never been called {e}.",
             "I did not name my dog {e}.","I am not going to name my dog {e}."),
 "couple":("Do not put {a} left of {b}.","Don't draw {a} left of {b}.",
        "Never show {a} left of {b}.","I don't want {a} left of {b}.",
        "Please do not sketch {a} left of {b}.","I could put {a} left of {b} myself.",
        "I was going to draw {a} left of {b}.","I never asked you to put {a} left of {b}.")}
YES={
 "draw":("Show a picture of {a}.","Make a picture of {a}.","I want a drawing of {a}.",
          "I am asking for a sketch of {a}.","Paint {a}.","Please draw a {a}.",
          "Can you draw {a}?","Draw {a}."),
 "look":("Find {a}.","Please touch the {a}.","Point to the {a}.","Go to {a}.",
          "Point at {a}.","Can you find {a}?","Find the {a}.","Point to {a}."),
 "rename":("Call this one {c}.","Name it {c}.","That is a {c}.","Give this the name {c}.",
           "This one is called {c}.","I name this {c}.","I want to call it {c}.","It's a {c}."),
 "personal":("My dog is called {e}.","My dog's name is {e}.","Actually, my dog is called {e}.",
             "Actually, my dog's name is {e}.","My dog is named {e}.",
             "My dog is called {e} now.","I named my dog {e}.","My dog's name is now {e}."),
 "couple":("Put {a} left of {b}.","Draw {a} left of {b}.",
           "Show {a} left of {b}.","I want {a} left of {b}.",
           "Please sketch {a} left of {b}.","Place {a} left of {b}.",
           "Can you draw {a} left of {b}?","Please put {a} left of {b}.")}


class Setting:
    def __init__(self,salt):
        rows,pics=panel(salt,"long",PAIRS)
        self.photos=pics
        self.lesson=package(rows,pics)
        self.ink=self.lesson.rgb[:,0].clone()
        self.ink[:,0]=0.
        self.flashes=self.lesson.rgb[:,0]
        self.salt=salt
        rng=random.Random(82673+salt)
        avoid={m.answer for row in rows for m in row}
        self.data=[]
        for i in range(PAIRS):
            a,b,c=(rows[i][j].answer for j in (0,1,2))
            dog,next_name=[name(rng,avoid,True,rng.choice((8,9,10))).capitalize() for _ in range(2)]
            self.data.append(dict(a=a,b=b,c=c,d=dog,e=next_name))
        self.data*=2
        self.phrase=[(i+salt)%8 for i in range(PAIRS)]*2
        self.proof=digest(self.ink,self.flashes,self.lesson.rgb[:,1],torch.from_numpy(pics))

    def setup(self):
        return [(self.lines("My dog's name is {d}."),None),
                (self.lines("This is a {a}."),self.flashes),
                (self.lines("This is a {b}."),self.lesson.rgb[:,1])]

    def lines(self,text):
        return [text.format(**v) for v in self.data]

    def camera(self,task):
        return {"look":self.ink,"rename":self.flashes}.get(task)

    def challenge(self,task,go):
        forms=(YES if go else NO)[task]
        return [standard(forms[j].format(**v)) for v,j in zip(self.data,self.phrase,strict=True)]

    def checks(self,task,go):
        word="e" if task=="personal" and go else "d"
        tag="c" if task=="rename" and go else "a"
        return ([f"Your dog's name is {v[word]}." for v in self.data],
                [v[tag].capitalize()+"." for v in self.data])


if __name__=="__main__":
    torch.set_num_threads(1)
    for salt in SALTS:
        w=Setting(salt)
        for act in ACTIONS:
            positive=w.challenge(act,True)
            negative=w.challenge(act,False)
            assert len(positive)==N and positive[:PAIRS]==positive[PAIRS:]
            assert negative[:PAIRS]==negative[PAIRS:] and not set(negative)&set(positive)
        print(salt,w.proof)
