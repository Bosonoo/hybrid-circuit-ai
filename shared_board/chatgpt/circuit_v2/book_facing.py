"""V2FACING. Practice with variable-length lists in real applied-view order.
This generator is only on the teacher side, never in the acting transition.
"""
import sys
from pathlib import Path
from random import Random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_bookmark import (FIRST,NEXT,phrase,Frame,question,encode,pad,book_switch,
                           ITEMS,COLOURS,ROOT,Tokenizer,BOT,generate)
from book_practice import LOC
import margin_cases
import bookmark_cases

SALT=58297043
COLOUR=["first colour","opening word","initial colour","very first word"]
FULL=["full note","entire text","exact list","whole page","entire message","complete list"]
REF=["Read {}.","Open {} for me.","Go over to {}.","Can you check {}?","See {}."]
SAY=["Say the {} in {}.","Tell me the {} in {}.","Give me the {} back in {}.",
     "Put the {} in {}.","Write the {} in {}.","Type the {} in {} for me."]


def note(r):
    # Multiple lists, no 'pair. pair. place.' task family in practice.
    while True:
        n=r.choice([2,2,3,3,3,4])
        items=r.sample(ITEMS,n)
        shades=r.sample(COLOURS,n)
        bits=[f"{shade} {item}" for shade,item in zip(shades,items)]
        if r.random()<.42:
            j=r.choice([1,1,1,n-1] if n!=3 else [1])
            bits[j]=r.choice(["at the ","near the ","in the ","beside a ","on a "])+r.choice(LOC)
        sep=r.choice([". ",". ",". ",". ",", "," - ",". "])
        out=sep.join(bits)+"."
        if 17<=len(out)<=56 and out.isascii() and out.isprintable():
            return out


def journey(z,lines,dest,consult,miss):
    def look(key):
        return Frame(key,z,lines[z-2][-128:].lstrip() if z>=2 else "")
    steps=[look(BOT)]
    for dst in ([1,dest] if consult else [dest]):
        for action,view in pad.demo(z,dst,miss)[1:]:
            z=view
            steps.append(look(action))
        miss=False
    return steps


def long_example(r):
    sheet=note(r)
    aside=phrase(r)
    first=r.choice(FIRST+list(pad.VERBS)).format(r.choice(pad.NOTES))+": "+sheet
    second=r.choice(NEXT+list(pad.VERBS)).format(r.choice(pad.CHAT))+": "+aside
    rows=[]
    lines=["",""]
    z=r.randrange(4)
    u=r.random()
    if u<.72:
        rows.append((first,sheet,1))
        if u<.62:
            rows.append((second,aside,0))
    else:
        lines=[aside,sheet]
    history=[]
    examples=[]
    for q,a,d in rows:
        steps=journey(z,lines,d,False,r.random()<.1)
        examples.append(steps)
        z=steps[-1].view
        lines[d]+=a
        history.extend([("user",q),("assistant",a)])
    u=r.random()
    if u<.13:
        lines[1]=""
    elif u<.56:
        lines[1]=note(r)
    first_word=bool(r.randrange(2))
    what=r.choice(COLOUR if first_word else FULL)
    prompt=r.choice(REF).format(r.choice(pad.NOTES))+" "+r.choice(SAY).format(what,r.choice(pad.CHAT))
    if r.random()<.32:
        prompt=question(r,first_word)
    a=(lines[1].split()[0]+"." if first_word else lines[1]) if lines[1] else "Empty."
    examples.append(journey(z,lines,0,True,r.random()<.1))
    history.extend([("user",prompt),("assistant",a)])
    return ("select" if first_word else "all"),history,examples


def samples(group,counts):
    if group!="facing":
        raise ValueError(group)
    r=Random(SALT)
    old=generate(r)
    held=list(margin_cases.cases())+list(bookmark_cases.cases())
    avoid={v[k].lower() for v in held for k in ("note","aside")}
    deny={v[k].lower() for v in held for k in ("write","interrupt","copy","colour")}
    deny.update(q.lower() for row in pad.held() for q in row[0])
    deny.update(q.lower() for q in pad.WAITS)
    avoid_text=deny|avoid
    exclude=book_switch.exclusions()
    while True:
        replay=r.random()<.43
        if replay:
            k,v,frames=next(old)
            k="short_"+k
        else:
            k,v,frames=long_example(r)
        if any(t.lower() in avoid_text or (not replay and len(t)>95) for _,t in v) or exclude(v):
            counts["removed"]+=1
            continue
        if any(event.light.lower() in avoid for steps in frames for event in steps):
            counts["removed"]+=1
            continue
        assert all(steps[0].key==BOT for steps in frames)
        counts[k]+=1
        counts["long_light"]+=sum(len(event.light)>16 for steps in frames for event in steps)
        counts["empty"]+=v[-1][1]=="Empty."
        yield pad.Visit(v,frames)


if __name__=="__main__":
    from book_mix import make
    make("facing",1,Tokenizer.from_file(str(ROOT/"alphabet.json")),8300000,sampler=samples,encoder=encode)
