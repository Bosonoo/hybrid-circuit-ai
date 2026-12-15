"""DW1. Reconstruct every question and answer exactly on the shared public text."""
from pathlib import Path
import hashlib
import re
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from world_units import world,Codec,source_id,Q,A,NAMES

# Sample and desired strings from Claude's circuit_v1.py.
SAMPLE = ["Hello.", "My dog's name is Rex.", "My picture is a small left square going right.",
          "The ball is under the left cup.", "What is my dog's name?", "Draw my picture.",
          "I swap the left cup and the right cup.", "No, my picture is a big zigzag going up.", "Where is the ball?",
          "What is my picture?", "Draw my picture.", "Draw a small right hook going down.", "Where do I live?"]
SAMPLE_WANT = ["Hello!", "Okay, your dog's name is Rex.", "Okay, your picture is a small left square going right.",
               "Okay, the ball is under the left cup.", "Your dog's name is Rex.", "666888444222", "Okay.",
               "Okay, your picture is a big zigzag going up.", "The ball is under the right cup.",
               "Your picture is a big zigzag going up.", "888888444444888888444444", "222444888", "I don't know."]

BENCH = dict(short=7000,long=7001,fresh=7200,extended=7201)
READERS = 64
CHARACTERS = 32001
PANEL = ("full","carry","links","cells","both")
LONG = ("long","extended")
PIC = world.SKILLS.index("picture")
OUTRIGHT = world.SKILLS.index("draw")
ASK = world.TURNS.index("ask")
DRAW = world.TURNS.index("draw")
LINE = re.compile(r"Q: ([^\n]+)\nA: ([^\n]+)\n")


def masks(z):
    kind,task,known,changes,gap,held = (z[:,i] for i in (2,3,4,5,6,8))
    q,d = task==ASK,task==DRAW
    told = q & (known==1)
    direct = d & (kind==OUTRIGHT)
    saved = d & (kind==PIC)
    assert np.array_equal(d,direct|saved)
    assert np.logical_or(~d,known==1).all()
    m = dict(told=told,far=told & (gap>=11),unknown=q & (known==0),
             named=direct,corrected=saved & (changes>0),
             namedNew=direct & (held==1),recallNew=saved & (held==1),
             namedOld=direct & (held==0),recallOld=saved & (held==0),
             remembered=saved,altered=told & (changes>0),
             first=told & (z[:,7]==0),tell=task==0,change=task==1,fill=task==3)
    for i,k in enumerate(world.KINDS):
        m[k] = told & (kind==i)
    return m


class Text:
    def __init__(self,c,k,count=READERS,n=CHARACTERS,seed=None):
        turns = world.LONG_TURNS if k in LONG else world.PRACTICE_TURNS
        self.modes = ("full",) if k in LONG else PANEL
        ids,spans = world.readers(BENCH[k] if seed is None else seed,count,n,turns,spans=True)
        assert ids.shape==(count,n)
        h = hashlib.blake2b(digest_size=16)
        h.update(ids.tobytes())
        rows,at,sessions = [],[],[]
        queries,targets = [],[]
        for i,(stream,span) in enumerate(zip(ids,spans,strict=True)):
            h.update(span.astype("<i8").tobytes())
            text = world.decode(stream)
            events,prev,start = [],0,len(queries)
            lines = list(LINE.finditer(text))
            for match,(a,b,_,_,_,_,_,s,_) in zip(lines,span,strict=True):
                q,y = match.group(1),match.group(2)
                assert match.start(2)==a and match.end()==b
                assert text[a:b]==y+"\n" and len(y)>0
                if s!=prev:
                    assert s==prev+1 and text[match.start()-2:match.start()]=="\n\n"
                    sessions.append((start,len(queries)))
                    start = len(queries)
                    events.append(c.question("\n"))
                at.append((i,len(events)))
                events.append(c.question(q))
                assert c.decode(c.encode(y,True))==(y,True)
                queries.append(q)
                targets.append(y+"\n")
                prev = s
            b = lines[-1].end()
            if text[b:b+1]=="\n":
                sessions.append((start,len(queries)))
            rows.append(events)
        self.fingerprint = h.hexdigest()
        self.inputs = torch.zeros(count,max(map(len,rows)),Q,dtype=torch.long)
        for i,r in enumerate(rows):
            self.inputs[i,:len(r)] = torch.tensor(r)
        self.at = torch.tensor(at).T.contiguous()
        self.sessions = sessions
        self.z = np.concatenate(spans,axis=0)
        self.masks = masks(self.z)
        self.q,self.y = queries,targets
        assert len(self.y)==len(self.z)==self.at.shape[1]
        assert all(turns[0]<=v-u<=turns[1] for u,v in sessions)
        assert all(self.y[j]==world.IDK+"\n" for j in np.where(self.masks["unknown"])[0])

    def summary(self):
        return dict(inputs=self.fingerprint,n=len(self.y),sessions=len(self.sessions),
                    ticks=self.inputs.shape[1],turns=int((self.inputs[:,:,0]!=0).sum()))

    def first_right(self,reply):
        valid = np.array([v==w for v,w in zip(reply,self.y,strict=True)])
        counts = {k:[int((mask&valid).sum()),int(mask.sum())] for k,mask in self.masks.items()}
        complete = int(sum(valid[i:j].all() for i,j in self.sessions))
        counts["sessions"] = [complete,len(self.sessions)]
        counts["all"] = [int(valid.sum()),len(self.y)]
        return counts


def restart_cases(c):
    rows = [(SAMPLE[:7],SAMPLE[7:],SAMPLE_WANT[7:])]
    for k in ("fresh","extended"):
        book = Text(c,k)
        for i,j in book.sessions:
            mid = (i+j)//2
            draws = book.z[mid:j,3]==DRAW
            if j-i>=6 and draws.any() and (~draws).any():
                rows.append((book.q[i:mid],book.q[mid:j],[s[:-1] for s in book.y[mid:j]]))
            if len(rows)==129:
                return rows
    raise AssertionError("Too few new stop cases")


def restore(code):
    table,stream = code["table"],code["ids"]
    assert len(table)==len(set(table)) and len(table)<=len(stream)
    assert set(stream)==set(range(len(table)))
    return [table[k] for k in stream]


def pack(answers):
    values = dict.fromkeys(answers)
    ids = {v:i for i,v in enumerate(values)}
    code = dict(table=list(values),ids=[ids[v] for v in answers])
    assert restore(code)==answers
    return code


if __name__=="__main__":
    c = Codec()
    for k in BENCH:
        b = Text(c,k)
        print(k,b.summary(),flush=True)
        assert b.first_right(restore(pack(b.y)))["sessions"]==[len(b.sessions)]*2
        assert all(m.any() for m in b.masks.values())
        print({name:int(b.masks[name].sum()) for name in
               ("told","far","unknown","named","corrected","namedNew","recallNew")})
    rows = restart_cases(c)
    print(len(rows),"restarts",source_id(repr(rows).encode()))
