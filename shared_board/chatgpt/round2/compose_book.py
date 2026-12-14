"""Z1. Link a remembered name to a different thing the user has said.

Only the generators and grader have access to the roles or answer key.
Training sees complete turns, the current picture and a motor demonstration.
"""
import numpy as np
from lessons import Q,A,ans
from scenes import scene,mask,instructor,COLOURS,SAY
from social_course import PETS,FORMS
from alias_practice import LINK,template
from direct_practice import LINK_MORE

INTRO = FORMS["animal"]
FIX = (
    "Actually, my {p}'s name is {x}.","I meant to say my {p} is called {x}.",
    "No, my {p} is called {x}.","No, my {p}'s name is {x}.",
    "Sorry, I call my {p} {x}.","Sorry, my {p} is called {x}.",
    "No, {x} is my {p}.","I meant {x} is my {p}.","Actually, my {p} is {x}.",
    "I made a mistake. My {p}'s name is {x}.","I should have said my {p} is called {x}.",
    "Let's change the name of my {p} to {x}.","I changed my {p}'s name to {x}.",
    "Call my {p} {x} now.","Wait, my {p}'s name is {x}.","I meant my {p} goes by {x}.")
QUESTION = (
    "What colour does my {p}'s name mean?","Which colour is my {p}'s name?",
    "Tell me the colour for my {p}.","What colour is the code for my {p}?",
    "Which colour does the name of my {p} stand for?",
    "What is the colour for my {p}'s name?","What does my {p}'s name mean?",
    "Name the colour for my {p}.","What does the name of my {p} mean?",
    "Which colour does my {p}'s name stand for?","What colour means my {p}'s name?",
    "What colour goes with my {p}?", "Can you tell me the colour for my {p}'s name?",
    "What is the colour of the spot for my {p}?","What colour did I give my {p}?",
    "Think of my {p}'s name. What colour is that?")
GO = (
    "Go to the colour for my {p}.","Please reach the spot for my {p}.",
    "Go to the spot for my {p}'s name.","Move to the colour my {p}'s name means.",
    "Reach the colour for my {p}.","Touch the colour for my {p}.",
    "Move to the spot named after my {p}.","Reach the colour for my {p}'s name.",
    "Go to the one my {p}'s name means.","Touch my {p}'s colour.",
    "Please move to the spot for my {p}.","Touch the spot for my {p}'s name.",
    "Point to the colour for my {p}.","Go to my {p}'s colour.",
    "Can you move to my {p}'s colour?","Go to the spot for my {p}.")
B = 48


class Connections:
    def __init__(self,d,c):
        self.names = np.array([c.add_word(x.capitalize()) for x in d["novel"] if x.lower() not in c.inp])
        assert len(self.names)>15000 and len(set(self.names))==len(self.names)
        def intro(k,forms):
            reply = c.ids(ans(d,k,True).format(v="ZZPRACONE"),True)
            reply = [-1 if t==c.add_word("ZZPRACONE") else t for t in reply]
            return [template(c,s.format(x="{x}",p=PETS[k]))+reply for s in forms]
        self.intro,self.correct = [np.array([intro(p,f) for p in range(2)]) for f in (INTRO,FIX)]
        def prompt(forms):
            return np.array([[c.ids(x.format(p=p)) for x in forms] for p in PETS])
        self.question,self.go = prompt(QUESTION),prompt(GO)
        self.colours = np.array([c.add_word(w) for w in COLOURS])
        self.links = np.array([template(c,v) for v in LINK+LINK_MORE])
        self.ack = np.array(c.ids("Okay.",True))
        self.tell = np.array([c.ids(x,True) for x in SAY[:3]])

    def draw(self,j,seed):
        # A block shares a history length, never a fixed target, pet or
        # centre. All link statements follow the last correction.
        rng = np.random.default_rng([778802,j,seed])
        draw = rng.integers
        h = 1 if j<550 or rng.random()<.22 else 2
        twice = bool(rng.integers(2))
        count = 3+int(twice)
        t = count+3*h+2
        x = np.zeros((B,t,Q+A),np.int32)
        new = rng.choice(self.names,size=(B,3*h+2),replace=False)
        paths = new[:,:3*h].reshape(B,3,h)
        order = rng.permuted(np.broadcast_to(np.arange(3),(B,3)),axis=1)
        # Rotate the two proposed pet names independently of link order.
        index = np.arange(B)
        fav = draw(2,size=B)
        other = 1-fav
        live = np.empty((B,2),np.int64)
        live[index,fav],live[index,other] = order[:,0],order[:,1]
        latest = paths[index[:,None],live,0]
        initial = new[:,-2:].copy()
        initial[index,fav] = np.where(draw(2,size=B).astype(bool),paths[index,order[:,2],0],initial[index,fav])
        if not twice:
            initial[index,other] = latest[index,other]
        first = draw(2,size=B)
        for k,pet in enumerate((first,1-first,fav,other)[:count]):
            table = self.intro if k<2 else self.correct
            value = (initial if k<2 else latest)[index,pet]
            z = table[pet,draw(table.shape[1],size=B)]
            x[:,k] = np.where(z<0,value[:,None],z)
        tail = np.concatenate((paths[:,:,1:],np.broadcast_to(self.colours[None,:,None],(B,3,1))),2)
        permutation = rng.permuted(np.broadcast_to(np.arange(3*h),(B,3*h)),axis=1)
        ix = (index[:,None],permutation)
        start,end = [a.reshape(B,3*h)[ix] for a in (paths,tail)]
        col = self.links[draw(len(self.links),size=(B,3*h))]
        x[:,count:-2,:Q] = np.where(col==-1,start[:,:,None],np.where(col==-2,end[:,:,None],col))
        x[:,count:-2,Q:] = self.ack
        ask = draw(2,size=B)
        which = np.where(rng.random(B)<.44,1-ask,ask)
        x[:,-2,:Q] = self.question[ask,draw(self.question.shape[1],size=B)]
        x[:,-2,Q:] = self.tell[live[index,ask]]
        x[:,-1,:Q] = self.go[which,draw(self.go.shape[1],size=B)]
        x[:,-1,Q:] = self.ack
        desired = live[index,which]
        assert x.min()>=0 and (x[:,:,Q:]==1).sum()==B*t
        screen = scene(rng,B,False)
        pos,act,v = instructor(rng,screen,desired,np.ones(B,bool))
        return (x,screen,mask(desired,np.full(B,3)),pos,act,v),paths,latest,ask,which

    def sample(self,j,seed):
        return self.draw(j,seed)[0]
