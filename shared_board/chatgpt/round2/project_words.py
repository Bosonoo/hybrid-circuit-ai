"""W1 practice stories. No held scene or condition label to the model."""
from itertools import permutations,product
import numpy as np
from picture_book import TRAIN,NAMES

ACK = "Okay."
SET = ("Include a {a}.","I want a {a} in our picture.","Put in a {a}.","We need a {a} too.",
       "There should be a {a}.","Add the {a}, please.","Let's have a {a}.","Use a {a}.",
       "For our picture I want a {a}.","There will be a {a}.","A {a}, please.","Add a {a}.")
CHANGE = ("Actually use a {a}.","Make it a {a} instead.","Change that to a {a}.",
          "I would prefer a {a}.","No, a {a} please.","I want a {a} instead.",
          "Put in a {a} instead.","Let's use a {a} this time.")
IF = ("If there's a {a}, add a {b}.","If we have a {a}, put in a {b}.",
      "If the picture includes a {a}, use a {b}.","If there is a {a}, use a {b} instead.",
      "If it has a {a}, make it a {b}.","If you have a {a}, include a {b}.",
      "If we chose a {a}, put in a {b} instead.","If you plan a {a}, add the {b}.")
ASK = ("What are we going to draw?","What is in our picture?","What will you draw?",
       "Tell me the plan.","Which three things will you draw?","What do we have in the picture?",
       "What are you planning to draw?","Remind me what we chose for our picture.",
       "What are the three things?","Tell me what is in the picture.")
GO = ("Please draw it now.","Draw it.","Make the picture now.","Paint it for me.",
      "Go ahead and draw it.","Sketch it please.","Now draw our picture.","Draw that for me.",
      "Draw what we planned.","Paint the picture.","Please sketch it now.","Draw it now.")


def response(scene):
    a,b,c = (family[i] for family,i in zip(NAMES,scene))
    return f"A {a}, a {b} and a {c}."


def direct(source):
    for j in range(3):
        for x in range(4):
            if x!=source[j]:
                finish = source.copy()
                finish[j] = x
                if finish.sum()%4!=0:
                    yield NAMES[j][x],finish


def conditional(source):
    # Every condition and proposed change can occur in both senses.
    for i,j in permutations(range(3),2):
        for x,y in product(range(4),repeat=2):
            if y==source[j]:
                continue
            truth = source[i]==x
            result = source.copy()
            result[j] = y
            if result.sum()%4!=0:
                yield truth,NAMES[i][x],NAMES[j][y],result if truth else source


class Requests:
    """A finite set of strings and transition examples for fast sampling."""
    def __init__(self,c,language=(SET,CHANGE,IF,ASK,GO)):
        from functools import lru_cache
        desc,change,cond,ask,go = language
        where = {tuple(t):i for i,t in enumerate(TRAIN)}
        @lru_cache(None)
        def text(p):
            return np.array(c.ids(p),np.int32)
        self.ack = np.array(c.ids(ACK,True),np.int32)
        self.known = np.array([c.ids(response(x),True) for x in TRAIN],np.int32)
        self.tell = np.array([[[text(p.format(a=v)) for p in desc] for v in g] for g in NAMES])
        self.edit = np.array([[np.r_[text(p.format(a=a)),where[tuple(t)]]
                               for a,t in direct(x) for p in change] for x in TRAIN],np.int32)
        self.cond = []
        for truth in (False,True):
            rows = [[np.r_[text(p.format(a=a,b=b)),where[tuple(t)]]
                     for yes,a,b,t in conditional(x) if yes==truth for p in cond] for x in TRAIN]
            self.cond.append(np.array(rows,np.int32))
        self.ask,self.go = [np.array([text(p) for p in forms]) for forms in (ask,go)]

    def game(self,rng,j,chat,n=24):
        # Three descriptions, then three revisions. The first revision may
        # just repeat an item. Some intervening turns are ordinary questions.
        r = np.arange(n)
        ri = lambda k:rng.integers(k,size=n)
        initial = ri(len(TRAIN))
        shape = TRAIN[initial]
        order = rng.random((n,3)).argsort(1)
        x = np.empty((n,15,16),np.int32)
        y = np.broadcast_to(self.ack,x.shape).copy()
        for t in range(3):
            k = order[:,t]
            x[:,t] = self.tell[k,shape[r,k],ri(self.tell.shape[2])]
        state = initial
        goals = []
        for step,t in enumerate((3,7,11)):
            normal = self.edit[state,ri(self.edit.shape[1])]
            yes,no = (v[state,ri(v.shape[1])] for v in self.cond[::-1])
            conditional = np.where(ri(2)[:,None]>0,yes,no)
            changed = np.where((rng.random(n)<(.68 if j>=1100 else 0.))[:,None],conditional,normal)
            if step==0:
                k = ri(3)
                repeat = self.tell[k,shape[r,k],ri(self.tell.shape[2])]
                hold = rng.random(n)<(.85 if j<700 else .30)
                changed = np.where(hold[:,None],np.column_stack((repeat,state)),changed)
            x[:,t],state = changed[:,:16],changed[:,-1]
            # In half the rows no ordinary interruption precedes the question.
            # Move that interruption to follow the drawing request in those rows.
            filler = chat[ri(len(chat))]
            offset = ri(2)
            x[r,t+3-offset*2] = filler[:,:16]
            y[r,t+3-offset*2] = filler[:,16:]
            x[r,t+1+offset] = self.ask[ri(len(self.ask))]
            y[r,t+1+offset] = self.known[state]
            x[r,t+2+offset] = self.go[ri(len(self.go))]
            goals.append(np.stack((r,t+2+offset,state),1))
        return np.concatenate((x,y),2),np.concatenate(goals)
