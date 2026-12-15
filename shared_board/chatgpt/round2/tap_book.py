"""K2. Practice examples and name generation. Not imported by the model."""
import numpy as np

from lessons import words,Q,spell
from guest_book import forbidden,held
from contact_book import PRESS,COLOURS

BATCH = 96
POOL = 32768
FIRST = 3
INTERVAL = 2
PETS = ("dog","cat")
TELL = (
    "My {p} is called {v}.","My {p}'s name is {v}.","I call my {p} {v}.",
    "The name of my {p} is {v}.","My {p} goes by {v}.","{v} is my {p}.")
EDIT = (
    "Actually, my {p} is called {v}.","Sorry, my {p}'s name is {v}.",
    "No, my {p}'s name is {v}.","I meant my {p} is called {v}.",
    "Wait, I call my {p} {v}.","Actually, the name of my {p} is {v}.",
    "No, {v} is my {p}.","Wait, my {p}'s name is {v}.")
TYPE = (
    "Type my {p}'s name.","Please type the name of my {p}.","Type the name of my {p}.",
    "Use the keyboard to type my {p}'s name.","Can you type my {p}'s name?",
    "Type in my {p}'s name.","Enter my {p}'s name.","Please type my {p}'s name.",
    "Please enter the name of my {p}.","Type in the name of my {p}.",
    "Fill in my {p}'s name.","Put my {p}'s name in the box.",
    "Enter the name of my {p}.","Use the keys to type the name of my {p}.",
    "Write my {p}'s name in the box.","I want you to type my {p}'s name.",
    "Would you type the name of my {p}?","Can you enter my {p}'s name?",
    "Please type in my {p}'s name.","Type my {p}'s name here.")
SAY = (
    "Tell me my {p}'s name.","What's my {p}'s name?","What is my {p} called?",
    "What is my {p}'s name?","Remind me what I call my {p}.","Say my {p}'s name.",
    "Who do I call my {p}?","Can you tell me the name of my {p}?",
    "What name does my {p} go by?","What do I call my {p}?")
WAIT = (
    "Don't type my {p}'s name.","Please don't type the name of my {p}.",
    "I can type my {p}'s name.","Do not enter the name of my {p}.",
    "Wait before typing anything.","Don't type.","Can you see the box?",
    "Did you type the name of my {p}?","My {p}'s name goes here.",
    "The keyboard is here.","I will type my {p}'s name.","I typed my {p}'s name.")
PRACTICE = (TELL,EDIT,TYPE,SAY,WAIT)


def names(rng,count,used,test=False,minimum=4,maximum=8,repeat=False):
    """Split on the entire case-folded value and exclude the old practice words."""
    group = ("bcdfghjklmnpqrstvwxyz","aeiou")
    result = []
    while len(result)<count:
        n = max(64,3*(count-len(result)))
        letters = rng.integers([len(group[i%2]) for i in range(maximum)],size=(n,maximum))
        lengths = rng.integers(minimum,maximum+1,n)
        doubles = (rng.random(n)<.28)|repeat
        at = rng.integers(2,lengths)
        for row,m,twin,j in zip(letters,lengths,doubles,at):
            key = [group[i%2][k] for i,k in enumerate(row[:m])]
            if twin:
                key[j] = key[j-1]
            raw = "".join(key)
            if raw not in used and held(raw)==test:
                used.add(raw)
                result.append(raw.capitalize())
                if len(result)==count:
                    break
    return result


def times(n):
    return FIRST+INTERVAL*np.arange(n)


class Tutor:
    def __init__(self,d,c):
        def bank(forms,put=False):
            rows = np.asarray([[c.ids(s.format(p=p,v="{v}"),template=True)
                                for s in forms] for p in PETS],np.int32)
            assert np.all((rows==-1).sum(2)==int(put))
            return rows
        self.say,self.edit,self.command,self.ask,self.wait = [
            bank(row,k<2) for k,row in enumerate(PRACTICE)]
        self.click = np.asarray([c.ids(x.format(v=v)) for x in PRESS for v in COLOURS],np.int32)
        self.chat = np.asarray([c.ids(q) for q,a,f in d["ordinary"]],np.int32)
        pool = names(np.random.default_rng(81146),POOL,forbidden(d,c))
        self.values = np.asarray([c.add_word(x) for x in pool],np.int32)
        self.letters = np.asarray([spell(x)[:8] for x in pool],np.int32)
        assert self.say.shape[-1]==Q and all(len(words(x))==1 for x in pool)

    def make(self,j,seed):
        rng = np.random.default_rng([158914,seed,j])
        ri = rng.integers
        n = BATCH
        row = np.arange(n)
        # Two animals and a different correction. Both statement orders,
        # both edited animals and both requests sampled independently.
        idx = ri(POOL,size=(n,3))
        while True:
            bad = (np.diff(np.sort(idx,axis=1),axis=1)==0).any(1)
            if not bad.any():
                break
            idx[bad] = ri(POOL,size=(bad.sum(),3))
        first = ri(2,size=n)
        edit = ri(2,size=n)
        request = ri(2,size=n)
        def pick(table,s,v=None):
            selected = table[s,ri(table.shape[1],size=n)]
            return selected if v is None else np.where(selected==-1,self.values[v,None],selected)
        one = pick(self.say,first,idx[row,first])
        two = pick(self.say,1-first,idx[row,1-first])
        fix = pick(self.edit,edit,idx[:,2])
        click = self.click[ri(len(self.click),size=n)]
        prefix = [one,two,fix]
        if ri(2):
            prefix.append(click)
        last = pick(self.command,request)
        who = np.where(edit==request,idx[:,2],idx[row,request])
        # Twelve blocks of eight. Eight type, one ask, one unrelated,
        # one click only and one mention without permission.
        last[64:72] = pick(self.ask,request)[64:72]
        last[72:80] = self.chat[ri(len(self.chat),size=8)]
        last[80:88] = click[80:88]
        last[88:] = pick(self.wait,request)[88:]
        # Never teach a timer input. Truncate the action demonstration
        # early in practice. Later include an extended quiet tail.
        ticks = (9 if j<420 else 15 if j<840 else 24 if j<2000 or j%6 else 56)
        target = np.zeros((n,ticks),np.int64)
        where = times(8)
        where = where[where<ticks]
        target[:64,where] = self.letters[who[:64],:len(where)]
        # Also practise silence from clean starts and the individual
        # openings, before a click or a type request has ever arrived.
        if j%10==9:
            seq = [*prefix,last]
            stop = ri(1,len(seq))
            data = np.stack(seq[:stop],axis=1)
            target.fill(0)
        else:
            data = np.stack([*prefix,last],axis=1)
        assert (data>=0).all()
        return data,target
