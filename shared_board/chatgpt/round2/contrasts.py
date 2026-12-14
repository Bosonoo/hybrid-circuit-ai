"""F1R. Paired counterexamples and varied language. Training data only."""
import itertools
import random
import numpy as np
from refer import Conversation,IMPLICIT,REPEAT
from lessons import Q,words
from rehearse import Longer,OPEN,END,INSERT
from polish_words import make
from picture_book import TRAIN,PROMPTS,sentence
from scenes import COLOURS,LOOK,SAY,SINGLE,NAMED,FAV,TELL,CORRECT,scene,mask


def variety():
    # Draw fragments, never words from any evaluation set.
    rng = random.Random(342591)
    one = rng.choice
    def change():
        head = one(("", "", "Um, ", "But ", "No. ", "Now ", "Look, ", "Oh, ", "Actually ",
                    "Sorry, ", "Oops! ", "One thing. ", "Hold on, ", "Wait a minute, ",
                    "On second thought, ", "Hang on. ", "One correction. ", "Sorry about that, "))
        subject = one(("it","it","this","that","the answer","that one","the right one"))
        verb = one((" is "," really is "," is actually "," is now "," was "," has to be ",
                    " should be "," should say "," would be "," will be "," needs to be "))
        first = one(("I meant ","I mean ","I should say ","I wanted to say ","I said ",
                     "I was trying to say ","I wanted ","I meant to tell you ","I should've said ",
                     "I was going to say ","I want it to be ","I'd like to change it to "))
        start = one((subject+verb,first,"please change that one to ","let's make that ",
                     "change this to ","it's ","that's ","make it ","replace it with ",
                     "we should use ","I want to put ","please put down ", "now it's "))
        end = one(("", "", "", " instead", " now", " for me", " this time", " please",
                   " from now on", " really", " actually", ", I mean", ", my mistake", ", okay"))
        return head+start+"{v}"+end+one((".", ".", "!", ""))
    def repeat():
        polite = one(("","", "will you ","can you ","could you ","please ","could you please ",
                      "would you ","I want you to ","I need you to ","I'd like you to "))
        detail = one(("it","that","the name","the answer","that one","the word","the last thing",
                      "the new one","what it is","what you heard","what I said","what I just said",
                      "what I told you","what I called it","the one I gave you"))
        act = one(("tell me ","repeat ","say ","give me ","say again ","tell me again ","read back "))
        start = one(("what is ","what was ","what's ","so what is ","and what was ",
                     "do you remember ","do you know ","can you remember ","what's ",
                     "remind me of ","I forgot, what is ","now what's "))
        question = one(("what did I tell you","what did I give you","what was my choice",
                        "what did I change","what did I say","what did I change that to",
                        "what was the last one","what did I say just then","what did you hear"))
        return (one((polite+act+detail,polite+act+detail,start+detail,question))
                +one(("", " now"," please"," again"," once more"," for me"," one more time",
                      " again please"," this time"," now please"))+one(("?","?",".","")))
    def sample(fn,base):
        extra,seen = [],set(base)
        while len(extra)<1200:
            t = fn()
            if rng.random()<.30:
                t = one(OPEN)+t
            if rng.random()<.30:
                parts = t.split()
                parts.insert(rng.randrange(len(parts)),one(INSERT))
                t = " ".join(parts)
            t = t[0].upper()+t[1:]
            if t in seen or len(words(t.format(v="X")))>Q:
                continue
            seen.add(t)
            extra.append(t)
        return list(base)*35+extra
    return sample(change,IMPLICIT),sample(repeat,REPEAT)


class Contrasts(Conversation):
    def __init__(self,d,c):
        super().__init__(d,c)
        self.w1 = make(c)
        def table(v,template=False):
            return np.array([c.ids(s,template=template) for s in v],np.int32)
        a,b = variety()
        self.forms.extend(a+b)
        self.a,self.b = table(a,True),table(b,True)
        self.draw = table([sentence(f,t,order) for t in TRAIN for f in PROMPTS
                           for order in itertools.permutations(range(3))])
        self.colour = table(LOOK)
        self.say = np.array([c.ids(s,True) for s in SAY],np.int32)
        self.commands = table(list(SINGLE+FAV)+[s.format(v=v) for s in NAMED for v in COLOURS])
        self.tell = table([TELL.format(v=v) for v in COLOURS])
        self.correct = table([CORRECT.format(v=v) for v in COLOURS])
        self.rgb = np.array([c.add_word(s) for s in COLOURS],np.int32)

    def twin(self,rng):
        # The two rows have identical earlier facts in the same order.
        # Exactly the same correction refers to opposite topics in the pair.
        # Paired practice is not paired inference. No loss couples the rows.
        pick = lambda a:a[rng.integers(len(a))]
        s,t,unknown = rng.choice(8,3,replace=False)
        def word():
            return pick(self.values if rng.random()<.9 else self.common_values)
        x,y,new,newer = [word() for _ in range(4)]
        while len({x,y,new,newer})!=4:
            x,y,new,newer = [word() for _ in range(4)]
        def form(i,tell=False):
            if rng.random()<.72:
                return pick(self.t[i] if tell else self.f[i])
            return pick(self.q[i,0 if tell else 2])
        def line(text,topic,v,role):
            r = np.concatenate((text,self.reply[topic,role]))
            r[r==-1] = v
            return r
        def identical(r):
            return [r,r]
        def rival(a,b):
            return [a,b]
        answer = [identical(line(form(i,True),i,v,0)) for i,v in ((s,x),(t,y))]
        rng.shuffle(answer)
        def bridge(n):
            for _ in range(n):
                answer.append(identical(pick(self.normal)))
        bridge(rng.integers(3))
        answer.append(rival(line(form(s),s,x,1),line(form(t),t,y,1)))
        def both(prompt,u,v,ack):
            return rival(line(prompt,s,u,int(not ack)),line(prompt,t,v,int(not ack)))
        if rng.random()<.33:
            answer.append(both(pick(self.b),x,y,False))
        answer.append(both(pick(self.a),new,new,True))
        answer.append(both(pick(self.b),new,new,False))
        if rng.random()<.42:
            answer.append(both(pick(self.b),new,new,False))
        again = rng.random()<.58
        if again:
            bridge(rng.integers(2))
            answer.append(rival(line(form(t),t,y,1),line(form(s),s,x,1)))
            s,t = t,s
            answer.append(both(pick(self.a),newer,newer,True))
            answer.append(both(pick(self.b),newer,newer,False))
            s,t = t,s
        bridge(rng.integers(1,22-len(answer)))
        audit = []
        for i,u,v in ((s,new,newer if again else x),(t,newer if again else y,new)):
            a = form(i)
            audit.append(rival(line(a,i,u,1),line(a,i,v,1)))
        audit.append(identical(line(form(unknown),unknown,0,2)))
        rng.shuffle(audit)
        answer.extend(audit)
        return np.array(answer,np.int32).transpose(1,0,2)

    def sample(self,seed,j):
        rng = np.random.default_rng([28849,j,seed])
        x = Longer.batch(self,seed,j+69000)
        pad = self.normal[rng.integers(len(self.normal),size=(20,24))].copy()
        for b in range(0,16,2):
            line = self.twin(rng)
            start = 0 if rng.random()<.6 else rng.integers(25-line.shape[1])
            pad[b+1] = pad[b]
            pad[b:b+2,start:start+line.shape[1]] = line
        pad[-4:,:15] = self.w1.game(rng,j+8000,self.normal,n=4)[0]
        for i in range(4):
            row = pad[i+16]
            row[15,:Q] = self.draw[rng.integers(len(self.draw))]
            row[15,Q:] = self.w1.ack
            old = rng.integers(3)
            new = (old+rng.integers(1,3))%3
            for k,index,forms in ((16,old,self.tell),(17,new,self.correct)):
                row[k,:Q] = forms[index]
                row[k,Q:] = self._reply(5,0,self.rgb[index])
        # Last six messages on four streams see a new screen each time.
        n = 24
        view = scene(rng,n,False)
        desired = rng.integers(3,size=n)
        number = rng.choice([1,1,1,0],size=n)
        rows = pad[-4:,-6:].copy().reshape(n,-1)
        rows[:,:Q] = self.colour[rng.integers(len(self.colour),size=n)]
        rows[:,Q:] = self.say[np.where(number==1,desired,3)]
        k = np.arange(0,n,3)
        number[k] = 3
        rows[k,:Q] = self.commands[rng.integers(len(self.commands),size=len(k))]
        rows[k,Q:] = self.w1.ack
        pad[-4:,-6:] = rows.reshape(4,6,-1)
        return np.concatenate((x,pad)),view,mask(desired,number)
