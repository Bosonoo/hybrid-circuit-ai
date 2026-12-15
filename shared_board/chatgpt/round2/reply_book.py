"""R1. A speaker chooses, keeps its choice and acts on it.
Only practice generation and scoring import this vocabulary.
"""
from typing import NamedTuple

import numpy as np

from lessons import Q,A,words,ans
from scenes import COLOURS,scene,mask,instructor
from social_course import SOCIAL
from guest_book import names,forbidden

OWN = tuple("I picked "+v+"." for v in COLOURS)
USER = tuple("You picked "+v+"." for v in COLOURS)
OK = "Okay."
B = 72
POOL = 16384
FILL = tuple((q,reply) for reply,qs in SOCIAL for q in qs)


class Words(NamedTuple):
    choose: tuple
    share: tuple
    animal: tuple
    amend: tuple
    recall: tuple
    self_query: tuple
    user_query: tuple
    move: tuple


FAMILIAR = Words(
    ("Pick a colour for yourself.","Please pick a colour.","Pick your colour.",
     "What colour do you pick?","Make your own colour choice.","Now pick a colour.",
     "Pick a colour of your own.","First pick your colour.","Which colour do you pick?",
     "Your turn to pick a colour.","Pick one colour.","Choose your own colour."),
    ("I picked {v}.","I pick {v}.","My pick is {v}.","My choice is {v}.",
     "I want {v} for my colour.","I will take {v}.","My colour is {v}.",
     "For me it is {v}.","I'll take {v}.","I want {v}.","I choose {v}."),
    ("My dog is called {v}.","I have a dog named {v}.","My dog's name is {v}.",
     "I call my dog {v}.","The name of my dog is {v}.","My dog goes by {v}."),
    ("Actually I pick {v}.","Wait, my colour is {v}.","Change my choice to {v}.",
     "I changed my mind. I want {v}.","No, I pick {v}.","My new choice is {v}.",
     "I'll take {v} instead.","Make mine {v}.","No, make mine {v}.",
     "Actually, my pick is {v}.","My choice is now {v}.","For me change it to {v}."),
    ("What is my dog's name?","What is my dog called?","What did I name my dog?",
     "Do you remember my dog's name?","Tell me the name of my dog."),
    ("What did you pick?","Which colour did you pick?","What was your colour?",
     "What colour did you pick?","Tell me your choice.","What was your choice?",
     "Tell me what you picked.","Which was your pick?","What is your colour?",
     "What did you choose?","Tell me your colour.","What is your pick?"),
    ("What did I pick?","Which colour did I pick?","What was my colour?",
     "What colour did I pick?","Tell me my choice.","What was my choice?",
     "Tell me what I picked.","Which was my pick?","What is my colour?",
     "What did I choose?","Tell me my colour.","What is my pick?"),
    ("Point to your colour.","Show me your choice.","Point to your choice.",
     "Go to your colour.","Show the colour you picked.","Move to your pick.",
     "Go to your pick.","Point to what you picked.","Reach your colour.",
     "Show your pick.","Touch the one you picked.","Move to your own colour."))


def check_words(book):
    for j,group in enumerate(book):
        assert len(group)==len(set(group))
        assert all(s.count("{v}")==int(j in (1,2,3)) for s in group)
        assert all(1<=len(words(s.format(v="green")))<=Q for s in group)
    assert all(len(words(reply))<A for reply in (*USER,*OWN,OK))


class Demonstrations:
    def __init__(self,d,c,book=FAMILIAR,extended=False):
        self.extended = extended
        check_words(book)
        self.where = []
        for j,group in enumerate(book):
            if j in (1,3):
                self.where.append(np.array([[c.ids(q.format(v=v)) for q in group] for v in COLOURS]))
            else:
                self.where.append(np.array([c.ids(q,template=j==2) for q in group]))
        self.me,self.you = [np.asarray([c.ids(a,True) for a in group]) for group in (OWN,USER)]
        self.name = np.asarray(c.ids(ans(d,0),True,True))
        self.ack = np.asarray(c.ids(OK,True))
        self.filler = np.array([c.ids(q)+c.ids(r,True) for q,r in FILL])
        self.pool = np.array([c.add_word(w) for w in names(np.random.default_rng(978515),
                              2,POOL,forbidden(d,c),False)])
        assert self.name.tolist().count(-1)==1

    def sample(self,j,seed):
        rng = np.random.default_rng([463620 if self.extended else 379903,seed,j])
        r = rng.integers
        # For each story, give all three acceptable demonstrations with
        # identical user inputs and identical request order. No group,
        # choice or order index is sent to the model.
        n = B//3
        def copies(upper):
            return np.tile(r(upper,size=n),3)
        who = self.pool[copies(POOL)]
        me = np.repeat(np.arange(3),n)
        them = copies(3)
        old = (them+copies(2)+1)%3
        x = np.zeros((B,8,Q+A),np.int32)
        x[:,:,Q:] = self.ack
        for t,row in enumerate(self.where):
            x[:,t,:Q] = (row[old if t==1 else them,copies(row.shape[1])]
                           if t in (1,3) else row[copies(len(row))])
        x[:,0,Q:] = x[:,5,Q:] = self.me[me]
        x[:,6,Q:] = self.you[them]
        x[:,4,Q:] = self.name
        rows,t,col = np.where(x<0)
        assert len(rows)==2*B
        x[rows,t,col] = who[rows]
        swap = copies(2)==1
        x[swap,5:7] = x[swap,5:7][:,::-1].copy()
        # Interrupt between the suggestion and the first follow-up.
        count = r(0,4) if j>550 and rng.random()<.61 else 0
        if self.extended and j>1700 and rng.random()<.50:
            count = r(3,9)
        if count:
            extra = self.filler[np.stack([copies(len(self.filler)) for _ in range(count)],1)]
            p = r(1,5)
            x = np.concatenate([x[:,:p],extra,x[:,p:]],1)
        view = scene(rng,B,False)
        pos,move,v = instructor(rng,view,me,np.ones(B,bool))
        return x,view,mask(me,np.full(B,3)),pos,move,v
