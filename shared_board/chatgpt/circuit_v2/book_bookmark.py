"""Training conversations for a persistent two-window simulator.

The contents sampled after a key action are sensory input only. A reply that
would open a document has to be chosen before its new text can appear.
"""
from collections import namedtuple
from pathlib import Path
from random import Random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import book_pad_data as pad
import book_switch
import bookmark_cases as held
from book_practice import ITEMS
from books_data import ANSWER,USER,BOT,BOS,END,OFFSET,Tokenizer,ROOT
from desk_words import COLOURS

DATA=7
W=16
FIRST=["Write this in {}","In {}, put","Please put this into {}","Write in {} exactly",
       "Could you type this in {}","Use {} to store","Put this note in {}","In {} write only these words",
       "Send to {}","Use {} for the phrase","In {} enter the words","Add this to {}"]
NEXT=["In {} type","Echo this to {}","Now go to {} and copy","Repeat in {}",
      "Please type only this in {}","Your next reply in {} should be","Use {} to answer with",
      "In {} say exactly","Could you copy the words below to {}","Give this back in {}"]
PHRASES=["the whole note","its full text","all the words","the exact words","everything on the page",
         "the entire line","the writing","the whole thing","what it says"]
PAINT=["only the colour","just the colour","the colour only","the first word","only the colour word",
       "what colour it says","its colour","just the colour word","the colour"]
OPEN=["Go back to {}.","Open {} again.","Look at {}.","Find {}.","Have a look in {}.",
      "Check what's in {}.","Please read {}.","Look in {} for me.","Return to {}."]
RELAY=["Tell me {} in {}.","In {1}, say {0}.","Reply with {} in {}.","Type {} into {}.",
       "Give me {} in {}.","Copy {} into {}.","Report {} in {}.","I want {} in {}."]
Frame=namedtuple("Frame","key view light")


def phrase(r):
    while True:
        t=f"{r.choice(COLOURS)} {r.choice(ITEMS)}."
        if len(t)<=W:
            return t


def question(r,colour):
    what=r.choice(PAINT if colour else PHRASES)
    notes,chat=r.choice(pad.NOTES),r.choice(pad.CHAT)
    return r.choice([
        r.choice(OPEN).format(notes)+" "+r.choice(RELAY).format(what,chat),
        f"In {chat}, tell me {what} from {notes}.",
        f"Could you get {what} from {notes} and type it in {chat}?",
        f"Read {notes} and write {what} in {chat}.",
        f"Say {what} in {chat} after reading {notes}."])


def after(view,surfaces):
    return surfaces[view-2][-W:].lstrip() if view>=2 else ""


def actions(z,surfaces,dest,consult,miss):
    events=[Frame(BOT,z,after(z,surfaces))]
    for goal in ([1,dest] if consult else [dest]):
        for key,screen in pad.demo(z,goal,miss)[1:]:
            z=screen
            events.append(Frame(key,z,after(z,surfaces)))
        miss=False
    return events


def generate(r):
    old=pad.histories(r)
    while True:
        z=r.randrange(4)
        if r.random()<.31:
            group,visit,targets=next(old)
            lines=["",""]
            plans=[]
            for ans,destination in zip(visit[1::2],targets,strict=True):
                steps=actions(z,lines,destination,False,r.random()<.12)
                z=steps[-1].view
                lines[destination]+=ans[1]
                plans.append(steps)
            yield "replay",visit,plans
            continue
        note,aside=phrase(r),phrase(r)
        first=r.choice(FIRST+list(pad.VERBS)).format(r.choice(pad.NOTES))+": "+note
        second=r.choice(NEXT+list(pad.VERBS)).format(r.choice(pad.CHAT))+": "+aside
        lines=["",""]
        labels=[]
        a=r.random()
        if a<.66:
            labels.extend([(first,note,1,False),(second,aside,0,False)])
        elif a<.78:
            labels.append((first,note,1,False))
        else:
            lines=[aside,note]
        transcript=[]
        plans=[]
        for q,v,destination,look in labels:
            steps=actions(z,lines,destination,look,r.random()<.10)
            z=steps[-1].view
            lines[destination]+=v
            plans.append(steps)
            transcript.extend((("user",q),("assistant",v)))
        variation=r.random()
        if variation<.21:
            lines[1]=""
        elif variation<.55:
            lines[1]=phrase(r)
        colour=bool(r.randrange(2))
        result=(lines[1].split()[0]+"." if colour else lines[1]) if lines[1] else "Empty."
        q=question(r,colour)
        plans.append(actions(z,lines,0,True,r.random()<.10))
        transcript.extend((("user",q),("assistant",result)))
        yield "colour" if colour else "copy",transcript,plans


def samples(group,counts):
    assert group=="bookmarks"
    test=list(held.cases())
    avoid={r[k] for r in test for k in ("note","aside")}
    reserved={v[k] for v in test for k in ("write","interrupt","copy","colour")}
    reserved.update(q for row in pad.held() for q in row[0])
    reserved.update(pad.WAITS)
    reject=book_switch.exclusions()
    for label,v,frames in generate(Random(43573091)):
        if reject(v) or any(t in reserved or t in avoid for _,t in v):
            counts["removed"]+=1
            continue
        if any(f.light in avoid for fs in frames for f in fs):
            counts["removed"]+=1
            continue
        assert len(v)==2*len(frames)
        counts[label]+=1
        counts["empty"]+=v[-1][-1]=="Empty."
        counts["ink"]+=sum(bool(f.light) for fs in frames for f in fs)
        yield pad.Visit(v,frames)


def encode(codec,cases):
    rows=[]
    for visit in cases:
        row=[BOS]
        for j,(role,text) in enumerate(visit):
            if role=="user":
                row.append(USER)
                row.append((text,0))
            else:
                for f in visit.views[j//2]:
                    row.append(f.key+((f.view+1)<<12)+(ANSWER if f.key!=BOT else 0))
                    if f.light:
                        row.extend([DATA,(f.light,0),DATA])
                row.append((text,ANSWER))
            row.append(END+(ANSWER if role=="assistant" else 0))
        rows.append(row)
    coded=iter(codec.encode_batch([a[0] for row in rows for a in row if isinstance(a,tuple)]))
    for row in rows:
        out=[]
        for value in row:
            if isinstance(value,tuple):
                out.extend(x+OFFSET+value[1] for x in next(coded).ids)
            else:
                out.append(value)
        yield out


if __name__=="__main__":
    from book_mix import make
    make("bookmarks",1,Tokenizer.from_file(str(ROOT/"alphabet.json")),8300000,sampler=samples,encoder=encode)
