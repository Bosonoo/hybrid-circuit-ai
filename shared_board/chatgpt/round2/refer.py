"""F1 practice. Learn which fact was meant using the ordinary reply target."""
import numpy as np
from lessons import Q,A,forms,correct
from rehearse import Longer,expansions
from project_words import Requests

IMPLICIT = (
    "Actually, it's {v}.", "No, I meant {v}.", "Sorry, that should be {v}.",
    "It's {v} now.", "I got that wrong. It's {v}.", "Change it to {v}.",
    "No, it's {v} instead.", "Make that {v}.", "I meant to say {v}.",
    "Wait, that's {v}.", "Oops, it's {v}.", "No, {v}.",
    "Actually, the answer is {v}.", "It's really {v}.", "That's changed to {v}.",
    "I meant {v}.", "Correction. It's {v}.", "No, that one is {v}.",
    "Please change that to {v}.", "It should be {v}.", "That is {v} now.",
    "I've changed it to {v}.", "Now it is {v}.", "Sorry, I meant {v}.",
)
REPEAT = (
    "Can you say that again?", "Tell me that again.", "And now?", "What is it now?",
    "Could you repeat that?", "What was that?", "Say it again, please.",
    "What did I just tell you?", "Tell me once more.", "So what is it?",
    "Can you repeat it for me?", "What is it again?", "Repeat that for me.",
    "Say that again.", "Tell me what it is.", "What's that now?",
    "What did I say it was?", "Now what is it?", "What was my answer?",
    "Say that one more time.", "What was it again?", "Could you remind me?",
    "And what did I change it to?", "What is the answer now?",
)


def extra(s):
    if s<5:
        n = ["dog","cat","sister","best friend","teacher"][s]
        t = [f"About my {n}, the name to use is {{v}}.", f"My {n} answers to {{v}}.",
             f"We named my {n} {{v}}.",f"My {n}'s called {{v}}.",
             f"{{v}} is what I call my {n}.",f"For my {n}, put down {{v}}.",
             f"The {n} in my life is called {{v}}.",f"I've got a {n} named {{v}}.",
             f"My {n}, {{v}}, is here.",f"We call my {n} {{v}}.",
             f"Remember this. My {n} is {{v}}.",f"{{v}} is my {n}'s name."]
        a = [f"Who did I pick for my {n}?",f"Do you know what I named my {n}?",
             f"Tell me who my {n} is.",f"My {n} goes by which name?",
             f"Can you give me my {n}'s name?",f"What's my {n} called?",
             f"Do you still know my {n}'s name?",f"Recall my {n} for me."]
    elif s<7:
        n = ["colour","food"][s-5]
        t = [f"{{v}} is my preferred {n}.",f"For {n}, I choose {{v}}.",
             f"My choice of {n} is {{v}}.",f"If it's {n} then {{v}} is my favourite.",
             f"My preferred {n} is {{v}}.",f"{{v}} would be my favourite {n}.",
             f"{{v}} is the {n} I love best.",f"When I pick a {n}, I pick {{v}}.",
             f"I choose the {n} {{v}}.",f"I go for {{v}} when it comes to {n}.",
             f"{{v}} is the best {n}.",f"The {n} I'd pick is {{v}}."]
        a = [f"What's my favourite {n}?",f"Tell me my preferred {n}.",
             f"What would I choose for {n}?",f"Can you say which {n} I like best?",
             f"Which {n} is my choice?",f"Did I pick a {n}?",f"Remind me of my favourite {n}.",
             f"Do you remember my top {n}?"]
    else:
        t = ["I am based in {v}.","My place is in {v}.","{v} is home for me.",
             "The name of my town is {v}.","My town is called {v}.","I live over in {v}.",
             "{v} is the town I live in.","I have moved home to {v}.","I am in {v} these days.",
             "I'm living in {v}.","{v} is where I am living.","My home is over in {v}."]
        a = ["Where's my home?","Which town is my home?","Do you know my town?",
             "What is the name of my town?","What place do I live in?",
             "Where did I tell you I live?","Tell me where my home is.","Where am I living?"]
    return t,a


class Conversation(Longer):
    """One update of 24 streams, 24 messages each. Labels stay in this sampler."""
    def __init__(self,d,c):
        super().__init__(d,c)
        self.w1 = Requests(c)
        def table(text):
            return np.array([c.ids(z,template=True) for z in text],np.int32)
        self.a = table(IMPLICIT)
        self.b = table(REPEAT)
        self.t,self.f = [],[]
        for s in range(8):
            direct,ask,other,otherq = expansions(d,s)
            tt,qq = extra(s)
            tell = direct*4+other+tt*2
            queries = ask*3+otherq+qq*2
            self.forms.extend(tell+queries)
            self.t.append(table(tell))
            self.f.append(table(queries))
        self.forms.extend(IMPLICIT+REPEAT)
        self.values = np.unique(self.fresh)
        self.common_values = np.unique(self.common)

    def pair(self,rng):
        def pick(arr):
            return arr[rng.integers(len(arr))]
        def value():
            return pick(self.values if rng.random()<.85 else self.common_values)
        # Noise words can coincide with ordinary vocabulary. Capitalization
        # carries no information about which of the two topics to correct.
        def put(x,s,k,v):
            r = np.concatenate((x,self.reply[s,k]))
            r[r==-1] = v
            return r
        s,t,u = rng.choice(8,3,replace=False)
        first,second,new = value(),value(),value()
        while len({first,second,new})!=3:
            second,new = value(),value()
        def ask(slot,v):
            return put(pick(self.f[slot]),slot,1,v)
        def follow(slot,v):
            return put(pick(self.b),slot,1,v)
        def change(slot,v):
            return put(pick(self.a),slot,0,v)
        start = [put(pick(self.t[s]),s,0,first),put(pick(self.t[t]),t,0,second)]
        rng.shuffle(start)
        before = ([pick(self.normal) for _ in range(rng.integers(4))]+[ask(s,first)])
        if rng.random()<.15:
            before = [] if np.array_equal(start[-1][Q:],self._reply(s,0,first)) else before
        if rng.random()<.22:
            before.append(follow(s,first))
        seq = start+before+[change(s,new),follow(s,new)]
        if rng.random()<.35:
            seq.append(follow(s,new))
        seq += [pick(self.normal) for _ in range(rng.integers(5))]
        audit = [ask(s,new),ask(t,second),put(pick(self.f[u]),u,2,0)]
        rng.shuffle(audit)
        seq += audit
        return np.array(seq,np.int32)

    def _reply(self,s,k,v):
        a = self.reply[s,k].copy()
        a[a==-1] = v
        return a

    def batch(self,seed,j):
        long = super().batch(seed,j+50000)
        rng = np.random.default_rng([9291,seed,j])
        panel = self.normal[rng.integers(len(self.normal),size=(12,24))].copy()
        for b in range(9):
            story = self.pair(rng)
            u = rng.integers(25-len(story))
            panel[b,u:u+len(story)] = story
        # Only W1's replies enter this new loss. Ordinary talk surrounds it.
        stories,_ = self.w1.game(rng,2800,self.normal,n=3)
        panel[9:,:15] = stories
        return np.concatenate((long,panel))
