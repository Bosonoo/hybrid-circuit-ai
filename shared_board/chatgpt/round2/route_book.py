"""Y1. The board game exists only in this lesson writer and its exam."""
from typing import NamedTuple

import numpy as np
from lessons import Q,A
from scenes import COLOURS,scene,mask,instructor

ANSWER = tuple("We are on "+v+"." for v in COLOURS)
OK = "Okay."


class Language(NamedTuple):
    opening: tuple
    walk: tuple
    reverse: tuple
    wait: tuple
    combine: tuple
    question: tuple
    point: tuple

    def actions(self):
        together = tuple(a+x+" then "+y+"." for a,x,y in self.combine)
        other = tuple(a+y+" then "+x+"." for a,x,y in self.combine)
        return self.walk,self.reverse,self.wait,together,other


FAMILIAR = Language(
    ("Start our game on {v}.","Start on {v}.","We start on {v}.",
     "We are on {v} to start.","Start the game on {v}.","Let's start on {v}.",
     "Start us on {v}.","Let's play. We start on {v}.","Our first spot is {v}.",
     "Start the board game at {v}.","Start at {v}.","Our game starts on {v}."),
    ("Take a step.","Step ahead.","Take one step.","One step please.",
     "Walk one step.","Move one step.","Go one step.","Take one more step.",
     "Now take a step.","Move a step ahead.","Please take one step.","Step now."),
    ("Turn around.","Please turn around.","Now turn around.","Turn round.",
     "Turn to face the other way.","Face the other way.","Turn the other way.",
     "Turn around now.","Turn round please.","Please face the other way."),
    ("Wait.","Wait here.","Stay put.","Stay here.","Don't move.",
     "Keep still.","Please wait.","Hold still.","Do not move.","Stay still."),
    tuple((prefix,x,y) for prefix in ("Now ","Please ","Let's ","This time ")
          for x in ("turn around","turn round","face the other way")
          for y in ("step","take one step","go one step","take a step")),
    ("Where are we?","What colour are we on?","Which colour are we on?",
     "Tell me where we are.","Which spot are we on?","What spot are we on?",
     "Can you tell me where we are?","What is our colour?","Where are we now?",
     "Tell me our colour.","Name the colour we are on.","What colour are we on now?"),
    ("Show our place.","Show me where we are.","Move to our spot.",
     "Reach our spot.","Go to our colour.","Now show me our spot.",
     "Touch the colour we are on.","Move to the spot we are on.",
     "Show me our colour.","Touch our spot.","Go to our spot.","Show our colour."))


def state(start,actions):
    """Target generator. State labels are never returned with a batch."""
    p = np.asarray(start).copy()
    d = np.ones_like(p)
    history = [p]
    for a in np.moveaxis(actions,-1,0):
        # 0 step, 1 reverse, 2 wait, 3 reverse then step, 4 step then reverse.
        p = (p + d*np.where(a==3,-1,(a==0)|(a==4)))%3
        d = d*np.where((a==1)|(a>=3),-1,1)
        history.append(p)
    return np.stack(history,-1),d


def held(actions):
    """Reserve about a quarter of 8-action sequences, ignoring the opener,
    names of colours, prompt wording and every other source of variation.
    """
    assert actions.shape[-1]==8
    key = actions @ (5**np.arange(8))
    # Mix before taking the high bits so a one-digit difference isn't
    # excluded at some positions by the choice of a single multiplier.
    for _ in range(2):
        key = (((key>>16)^key)*73244475)&0xffffffff
    return key<(1<<30)


def twins(rng,n,length,test):
    """Each crossing changes the order of two moves in one message.
    Do not train on either half of any reserved action history."""
    one = np.empty((n,length),dtype=np.int64)
    two = one.copy()
    changed = np.empty(n,dtype=np.int64)
    rows = np.arange(n)
    while len(rows):
        first = rng.integers(5,size=(len(rows),length))
        ix = np.arange(len(rows)),rng.integers(length,size=len(rows))
        first[ix] = rng.integers(3,5,size=len(rows))
        second = first.copy()
        second[ix] = 7-first[ix]
        one[rows],two[rows],changed[rows] = first,second,ix[1]
        if length!=8:
            break
        rows = rows[(held(first)!=test)|(held(second)!=test)]
    return one,two,changed


GROUP = 12
B = 6*GROUP
DEPTH = 8


class Travels:
    def sample(self,j,seed):
        # Shared alias_fit.batch asks each lesson for sample.
        return self.draw(j,seed)

    def __init__(self,c):
        self.open = np.array([[c.ids(s.format(v=v)) for s in FAMILIAR.opening] for v in COLOURS])
        self.prompts = [np.array([c.ids(s) for s in group]) for group in
                        (*FAMILIAR.actions(),FAMILIAR.question,FAMILIAR.point)]
        self.ack = np.array(c.ids(OK,True))
        self.reply = np.array([c.ids(s,True) for s in ANSWER])

    def draw(self,j,seed,increment=530,salt=607533):
        rng = np.random.default_rng([salt,j,seed])
        r = rng.integers
        # First learn short games. Expose the same action history from
        # all starts as well as in both orders. No model is given these groups.
        maximum = min(8,1+j//increment)
        length = maximum if rng.random()<.63 else r(1,maximum+1)
        mid = rng.random()<(.73 if j<3600 else .31)
        length_q = 0 if not mid else int(min(3,length))
        first,second,x = twins(rng,GROUP,length,False)
        # Also practise histories that contain no composite action.
        for i in range(GROUP//3):
            while True:
                part = r(3,size=(2,length))
                if length!=8 or not held(part).any():
                    first[i],second[i] = part
                    break
        steps = np.repeat(np.vstack((first,second)),3,axis=0)
        start = np.tile(np.arange(3),2*GROUP)
        answer = state(start,steps)[0]
        # A question can interrupt the game, but no answer or generated
        # word is ever supplied as input to a later message.
        before = set(rng.choice(length,size=length_q,replace=False))
        t = length+3+length_q
        x = np.empty((B,t,Q+A),np.int32)
        x[:,:,Q:] = self.ack
        def index(size):
            return np.tile(np.repeat(r(size,size=GROUP),3),2)
        x[:,0,:Q] = self.open[start,index(self.open.shape[1])]
        j0 = 1
        for k in range(length+1):
            if k in before or k==length:
                x[:,j0,:Q] = self.prompts[5][index(len(self.prompts[5]))]
                x[:,j0,Q:] = self.reply[answer[:,k]]
                j0 += 1
            if k<length:
                pick = index(100000)
                for move in range(5):
                    use = steps[:,k]==move
                    w = self.prompts[move]
                    x[use,j0,:Q] = w[pick[use]%len(w)]
                j0 += 1
        assert j0==t-1
        x[:,-1,:Q] = self.prompts[6][index(len(self.prompts[6]))]
        assert (x[:,:,Q:]==1).sum()==B*t and x.min()>=0
        end = answer[:,-1]
        screen = scene(rng,B,False)
        pos,act,velocity = instructor(rng,screen,end,np.ones(B,dtype=bool))
        return x,screen,mask(end,np.full(B,3)),pos,act,velocity
