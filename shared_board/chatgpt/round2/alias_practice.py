"""H1 alias chains. The network sees the messages, pixels and its own position."""
import numpy as np
from lessons import Q,ans
from scenes import COLOURS,SAY,TELL,CORRECT,NAMED,FAV,SINGLE,LOOK,scene,mask,instructor
from project_words import Requests
from picture_book import TRAIN,PROMPTS,sentence
from rehearse import Longer


LINK = ("{x} means {y}.","{x} stands for {y}.","Use {x} for {y}.",
        "Let's call {y} by the name {x}.","{x} is another word for {y}.",
        "When I say {x}, I mean {y}.","{x} is short for {y}.",
        "The word {x} means {y}.","If you hear {x}, it means {y}.",
        "I use {x} to mean {y}.","{y} is what I mean by {x}.",
        "I call {y} by the name {x}.","Read {x} as {y}.","By {x} I mean {y}.",
        "Remember, {x} means {y}.","{x} is a name for {y}.")
QUERY = ("What colour does {x} mean?","Which colour is {x}?",
         "Tell me the colour for {x}.","Tell me what {x} means.","What colour is {x}?",
         "Which colour does {x} stand for?","Name the colour {x} means.",
         "What do I mean by {x}?","What colour do I call {x}?","What is the colour for {x}?")
ACTION = ("Go to {x}.","Touch {x}.","Go to the {x} spot.","Reach the spot called {x}.",
          "Move to {x}.","Point to {x}.","Please move to the {x} spot.",
          "Move to the one I call {x}.","Go over to {x}.","Please touch {x} now.")
B,T = 48,12
ALIAS = 36
SEEN = 32


def template(c,pattern):
    # Sentinels are consumed by the practice sampler, never by the model.
    a = c.add_word("ZZPRACONE")
    b = c.add_word("ZZPRACTWO")
    return [-1 if i==a else -2 if i==b else i for i in c.ids(pattern.format(x="ZZPRACONE",y="ZZPRACTWO"))]


class Course:
    def __init__(self,d,c):
        self.old = Longer(d,c)
        self.game = Requests(c)
        self.known = np.array([c.add_word(i) for i in COLOURS])
        self.aliases = np.array([c.add_word(x.capitalize()) for x in d["novel"] if x.lower() not in c.inp])
        assert len(self.aliases)>15000
        self.forms = [np.array([template(c,t) for t in items]) for items in (LINK,QUERY,ACTION)]
        self.ack = np.array(c.ids("Okay.",True))
        self.unknown = np.array(c.ids(d["unknown"],True))
        self.say = np.array([c.ids(q,True) for q in SAY])
        self.ask = np.array([c.ids(q) for q in LOOK])
        self.told = np.array([[c.ids(q.format(v=v))+c.ids(ans(d,5,True).format(v=v),True)
                               for v in COLOURS] for q in (TELL,CORRECT)])
        self.request = [np.array([[c.ids(q.format(v=v)) for v in COLOURS] for q in group])
                        for group in (SINGLE,NAMED,FAV)]
        self.caption = np.array([[c.ids(sentence(t,k,(2,0,1))) for t in PROMPTS] for k in TRAIN])
        self.chat = self.old.normal

    def sample(self,j,seed):
        rng = np.random.default_rng([459211,j,seed])
        ri = rng.integers
        screen = scene(rng,B,False)
        desired = ri(3,size=B)
        active = np.arange(B)<SEEN
        number = np.full(B,3)
        seq = self.chat[ri(len(self.chat),size=(B,T))].copy()
        # Keep the older interactions as spoken tasks alongside the new ones.
        seq[ALIAS:] = self.old.batch(seed,j+18000)[:,:T]
        exchange,_ = self.game.game(rng,3000,self.chat,3)
        seq[40:43,:10] = exchange[:,:10]
        seq[43:45,9,:Q] = self.caption[ri(len(TRAIN),size=2),ri(len(PROMPTS),size=2)]
        seq[43:45,9,Q:] = self.ack
        seq[40:45,10:] = self.chat[ri(len(self.chat),size=(5,2))]
        col = desired[41]
        seq[41,-1,:Q],seq[41,-1,Q:] = self.ask[ri(len(self.ask))],self.say[col]
        number[41] = 1
        for k,options in enumerate(self.request):
            i = 45+k
            v = desired[i]
            active[i] = True
            if k==0:
                number[i] = 1
            if k==2:
                seq[i,-3],seq[i,-2] = self.told[0,(v+ri(1,3))%3],self.told[1,v]
            seq[i,-1,:Q],seq[i,-1,Q:] = options[ri(len(options)),v],self.ack

        # Three paths in random order. Length, screen layout and terminal
        # colours are independent. Only the current text is ever an input.
        prompt = self.forms
        def utterance(k,x,y=0):
            row = prompt[k][ri(len(prompt[k]))].copy()
            row[row==-1] = x
            row[row==-2] = y
            return row
        for i in range(ALIAS):
            n = 1 if j<650 else (ri(1,3) if j<1450 else ri(1,4))
            if j>=2200 and rng.random()<.55:
                n = 3
            ix = rng.choice(self.aliases,size=3*n+1,replace=False)
            paths = ix[:-1].reshape(3,n)
            tail = np.column_stack((paths[:,1:],self.known))
            where = rng.choice(T-2,size=n*3,replace=False)
            for t,x,y in zip(where,paths.flatten(),tail.flatten()):
                seq[i,t,:Q] = utterance(0,x,y)
                seq[i,t,Q:] = self.ack
            choice = desired[i]
            tag = paths[choice,0 if rng.random()<.8 else ri(n)] if i<SEEN else ix[-1]
            # Sometimes ask about one and then move to a different one.
            other = ri(3) if rng.random()<.42 else choice
            if i<SEEN or other!=choice:
                ask = paths[other,0]
                ack = self.say[other]
            else:
                ask,ack = tag,self.unknown
            if rng.random()<.84:
                seq[i,-2,:Q],seq[i,-2,Q:] = utterance(1,ask),ack
            seq[i,-1,:Q] = utterance(2,tag)
            seq[i,-1,Q:] = self.ack if i<SEEN else self.unknown
        assert seq.min()>=0 and (seq[:,:,Q:]==1).sum()==B*T
        pos,act,velocity = instructor(rng,screen,desired,active)
        return seq,screen,mask(desired,number),pos,act,velocity
