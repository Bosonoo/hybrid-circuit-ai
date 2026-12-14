"""H1R. Only training materials. All aliases still come from the original practice set."""
import itertools
import numpy as np
from lessons import words,Q
from alias_practice import Course,LINK,QUERY,ACTION,template,ALIAS
from contrasts import Contrasts

LINK_MORE = (
    "To me {x} means {y}.","The name {x} means {y}.","For short, {x} means {y}.",
    "Let {x} stand for {y}.","When you see {x}, think of {y}.",
    "When you hear {x}, think of {y}.","For today {x} is {y}.",
    "Think of {x} as {y}.","Remember {x} as {y}.","{x} is code for {y}.",
    "Understand {x} as {y}.","Use {x} to say {y}.","We use {x} to mean {y}.",
    "I want {x} to stand for {y}.","I use the name {x} for {y}.",
    "{x} is my word for {y}.","{x} is what I call {y}.",
    "Call {y} by the name {x}.","My name for {y} is {x}.",
    "I call {y} {x}.","{y} has the name {x}.",
    "For {y} I say {x}.","For {y} use the name {x}.",
    "In place of {y} I use {x}.","If I use {x}, I mean {y}.",
    "I use {x} in place of {y}.","{x} stands in for {y}.",
    "I mean {y} when I say {x}.","When I say the word {x}, think of {y}.",
    "Read the name {x} as {y}.","{y} is what {x} means.",
    "Please let {x} mean {y}.","The word {x} is my name for {y}.",
    "I say {x} to mean {y}.","By the word {x} I mean {y}.")
QUESTION_MORE = (
    "Which colour does {x} mean?","What is the colour called {x}?",
    "Which colour means {x}?","What is the meaning of {x}?",
    "Can you name the colour for {x}?","Can you tell me what {x} means?",
    "What colour do I mean by {x}?","What colour was {x}?",
    "Which colour was {x}?","I used the name {x}. What colour is it?",
    "What colour does {x} stand for?","Do you know what {x} means?",
    "Can you remember the colour for {x}?","Tell me what colour I call {x}.",
    "Tell me which colour I mean by {x}.","What colour is the one I call {x}?",
    "Which of the colours is {x}?","{x} is which colour?",
    "Remind me of the colour called {x}.","Which colour did I name {x}?")
ACTION_MORE = (
    "Head to {x}.","Point at {x}.","Go over to the one called {x}.",
    "Find {x}.","Reach {x}.","Go to the one called {x}.",
    "Move over to the one called {x}.","Point to the {x} spot.",
    "Move to the spot named {x}.","Point at the one named {x}.",
    "Touch the one I call {x}.","Go to the {x} target.","Touch the spot called {x}.",
    "Move to the one named {x}.","Can you touch {x}?","Can you point at {x}?",
    "Can you go to {x}?","Can you move to {x}?","Can you find {x}?",
    "Take the pointer to {x}.","Move the mouse to {x}.","Move the pointer to {x}.",
    "Reach the spot I call {x}.","Go to the colour I call {x}.")


def forms():
    result = []
    for k,(old,extra) in enumerate(((LINK,LINK_MORE),(QUERY,QUESTION_MORE),(ACTION,ACTION_MORE))):
        starts = ("","Today, ","Remember this. ","This time ","For us ","In this game, ") if k==0 else (
            "","Now ","Okay, ","Please, could you ","All right. ","For me, ")
        ends = (""," today"," this time"," for now") if k==0 else (""," please"," for me"," now")
        raw = []
        for template_,a,b in itertools.product(old+extra,starts,ends):
            v = template_
            if a and not v.startswith("{"):
                v = v[0].lower()+v[1:]
            if a=="Please, could you " and (v.startswith(("can ","do ","what ","which ","please ","how ","i ","remind")) or "?" in v):
                continue
            t = a+v[:-1]+b+v[-1]
            if len(words(t.format(x="First",y="Second")))<=Q:
                raw.append(t)
        result.append(tuple(raw))
    return tuple(result)


class Direct(Course):
    def __init__(self,d,c):
        super().__init__(d,c)
        self.past = Contrasts(d,c)
        self.expanded = []
        for old,extra,more in zip(self.forms,(LINK_MORE,QUESTION_MORE,ACTION_MORE),forms()):
            expanded = np.array([template(c,t) for t in more])
            simple = np.array([template(c,t) for t in extra])
            sample = lambda v:np.tile(v,(max(1,len(expanded)//len(v)),1))
            self.expanded.append(np.concatenate([sample(old),sample(old),sample(simple),expanded]))
        self.forms = self.expanded

    def sample(self,j,seed):
        x,view,visible,xy,move,v = super().sample(j+27110,seed)
        rng = np.random.default_rng([89217,j,seed])
        # Keep the last earlier response and its frame unchanged. First
        # eleven messages in two pairs rehearse previous corrections.
        for k in (ALIAS,ALIAS+2):
            y = self.past.twin(rng)
            n = min(y.shape[1],x.shape[1]-1)
            x[k:k+2,:n] = y[:,:n]
        return x,view,visible,xy,move,v
