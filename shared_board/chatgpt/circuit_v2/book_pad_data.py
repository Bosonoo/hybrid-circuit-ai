"""Supervise a few key edges and their visual consequences at practice only.

The input at each edge is always the image *after that edge*. Two runs with
identical visible histories have identical inputs through the decision point.
Only the training labels specify the requested surface. No destination bit,
output length, hidden script, failure flag or future frame goes to the model.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from random import Random
from itertools import chain
from books_data import BOS,USER,BOT,END,ANSWER,OFFSET,ROOT,Tokenizer
from desk_words import COLOURS,turns
from book_practice import ITEMS
import book_switch
from pad_cases import examples as held,WAITS

TAB,ENTER,ESC=4,5,6
CHAT=("chat","our chat","this chat","the chat","the chat pane","the chat window")
NOTES=("my notebook","my notes","the notebook","the notes","the notes pane","the notebook window")
VERBS=("Please copy this to {}","Type into {}","In {}, write","Use {} and type",
       "Write the following in {}","Only type these words in {}","Put these words in {}",
       "In {} repeat","Open {} and copy","Could you put this in {}","Please go to {} and type",
       "In {} I need","Write in {}","Copy in {} exactly","Type the words in {}","Please put in {}",
       "I want you to write in {}","Put this in {}","I need this in {}","Enter this in {}")
HOLD=("Please wait before writing in the notebook.","Don't put it in my notes yet. Just wait.",
      "Wait. No notes please.","I may want a note, but hold on.","Do not write anything in my notebook. Wait.",
      "Leave my notebook alone for now.","Don't open notes yet. Wait for me.",
      "We might write in my notes later. Please wait.","I need time. Don't type in the notebook.")


def demo(start,dest,miss):
    # Demonstration for the training renderer only. Not linked into the policy.
    z=start
    events=[(BOT,z)]
    if z>=2 and z!=dest+2:
        z-=2
        events.append((ESC,z))
    if z<2 and z!=dest:
        if miss:
            events.append((TAB,z))
        z=1-z
        events.append((TAB,z))
    if z<2:
        z+=2
        events.append((ENTER,z))
    assert z==dest+2
    return events


class Visit(list):
    def __init__(self,turns,examples):
        super().__init__(turns)
        self.views=examples
        assert 2*len(examples)==len(self)


def encode(codec,cases):
    tokens=iter(codec.encode_batch([t for v in cases for _,t in v]))
    for visit in cases:
        out=[BOS]
        for j,(role,_) in enumerate(visit):
            if role=="user":
                out.append(USER)
                mask=0
            else:
                for event,z in visit.views[j//2]:
                    out.append(event+((z+1)<<12)+(ANSWER if event!=BOT else 0))
                mask=ANSWER
            out.extend(i+OFFSET+mask for i in next(tokens).ids)
            out.append(END+mask)
        yield out


def histories(r):
    prior=iter(book_switch.visits())
    while True:
        f=r.randrange(100)
        if f<28:
            k,v=next(prior)
            goals=[0]*(len(v)//2)
            yield k,v,goals
            continue
        total=r.choice((1,1,1,2,2,3))
        code=[]
        chunks=[]
        for _ in range(total):
            dest=r.randrange(2)
            a,b=r.sample(ITEMS,2)
            v=f"{r.choice(COLOURS)} {a} {b}."
            if r.random()<.09:
                code.append(0)
                chunks.append(turns(r.choice(HOLD),"I'll wait."))
                continue
            where=r.choice(NOTES if dest else CHAT)
            stem=r.choice(VERBS).format(where)
            code.append(dest)
            chunks.append(turns(stem+": "+v,v))
        yield "write",list(chain.from_iterable(chunks)),code


def samples(group,counts):
    if group!="inkpad":
        raise ValueError("source")
    banned=book_switch.exclusions()
    phrases=[v[:-1] for _,v in held()]
    r=Random(61675036)
    for k,v,goals in histories(r):
        if banned(v) or any(t in WAITS or any(p in t.lower() for p in phrases) for _,t in v):
            counts["removed"]+=1
            continue
        z=r.randrange(4)
        hints=[]
        for dest in goals:
            plan=demo(z,dest,r.random()<.15)
            counts["start"+str(z)]+=1
            counts["notes" if dest else "chat"]+=1
            for event,w in plan:
                if event==TAB:
                    counts["resisted" if w==(z%2) else "tab"]+=1
                z=w
            hints.append(plan)
        counts[k]+=1
        yield Visit(v,hints)


if __name__=="__main__":
    from book_mix import make
    make("inkpad",1,Tokenizer.from_file(str(ROOT/"alphabet.json")),sampler=samples,encoder=encode)
