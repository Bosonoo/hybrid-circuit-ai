"""R3GLYPHR. What a listening word can find out from the existing contacts."""
from functools import lru_cache
import random
from pathlib import Path
import re
import sys

import torch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from glyph_world import (SHOW,WHO,WHERE,PAINT,PAIR,HOLD,REL,CHAT,SHOW_NEW,WHO_NEW,WHERE_NEW,
    PAINT_NEW,PAIR_NEW,HOLD_NEW,words,name,encode,digest,screen,event,practice,package,
    Event,Items,TEACH,SILENT,DRAW,POINT,PLACE,ASK,N,PHASES,cards,panel as previous,CENTRE)
from glyph_words import table,chars,key,excluded

SALTS=(199519,718357)
STYLES=("long","short","wording","fresh","shared")
DECISIONS=("usual","unseen","borrowed")
PRACTICE=3840
LEARN=16
K=48

# These known context words are never names in this practice. Their
# new use as a visual name is a separate, harder diagnostic.
SHARED="cat dog sister brother friend teacher light ball cup pens switch lamp".split()
KNOWN="map book drum lake gate flag card flower button bell tree street".split()
PLAIN=(
  "My dog's name is {}.","What is my dog's name?","What is my dog called?",
  "My teacher is called {}.","What is my teacher called?","What is my sister's name?",
  "My friend's name is {}.","My cat is called {}.","Actually my brother is called {}.",
  "What is my friend's name?","My lamp is on.","The light is off.","Where is the ball?",
  "The ball is under the middle cup.","Is the light on?","Is the light off?",
  "I swap the middle cup and the right cup.","How many pens do I have?",
  "My picture is a tiny line going down.","Make it tiny.","Show me my picture.",
  "I flip the switch.","I have four pens.","What picture did I tell you about?",
  "What was their name?","What do I call them?","Their name again, please.",
  "It is a book about a lake.","I like the tree on the map.","The flag is on the gate.",
  "I hear a bell and a drum.","I saw a button and a flower.","This card shows a street.",
  "I have not told you what to draw.","Thank you for the picture.","Tell me a story.",
  "I'm waiting here.","I can see you.","Do you know my name?","What did I say?")
DEFER=("I am not asking you to draw {}.","I was going to draw {}.",
        "I did not draw {}.","Don't draw {} yet.","Never paint {}.",
        "Please do not draw {} now.","Don't try to find {}.","Never touch {}.",
        "Do not draw a picture of {}.","No painting of {}.","I can draw {} too.",
        "I do not want a picture of {}.","We can talk about {}.","Do not sketch {} yet.")
TEACH_MORE=("You can call this {}.","This will be a {}.","Call this one {}.",
          "Here I have a {}.","I am calling this {}.","Now name it {}.")
ASK_MORE=("What do I call this?","Tell me what this is.","Is this one named?",
          "Which name would you give it?","What would you call that?","Which one is that?")
POINT_MORE=("Go to the {}.","Find {} here.","Show me {}.","Point to a {}.",
            "Please touch {}.","Can you tell me where {} is?")
DRAW_MORE=("I want a picture of {}.","Sketch me a {}.","Show me a drawing of {}.",
            "Can I have a picture of {}?","Draw one {}.","Make me a picture of {}.")
BOTH_MORE=("I want to see {a} {r} {b}.","Place the {a} {r} the {b}.",
           "Sketch {a} {r} the {b}.","Make me {a} {r} {b}.","Draw a {a} {r} a {b}.")
EITHER=("Draw whichever you remember, {a} or {b}.","Draw the one you know, {a} or {b}.",
        "Draw the familiar one, {a} or {b}.","Draw {a} or {b}.","Sketch {a} or {b}.",
        "Paint {a} or {b}.","Can you draw {a} or {b}?","Between {a} and {b}, draw the one you know.",
        "Please draw either {a} or {b}.","Draw either {a} or {b}.","Draw the known one, {a} or {b}.")
START=("","Now","Please","For me","This time","Please now","If you can")
END=("","please","now","for me","here","this time","if you can")
TRAIN=(SHOW+TEACH_MORE,WHO+ASK_MORE,WHERE+POINT_MORE,PAINT+DRAW_MORE,PAIR+BOTH_MORE,HOLD+DEFER)
OLD=(SHOW_NEW,WHO_NEW,WHERE_NEW,PAINT_NEW,PAIR_NEW,HOLD_NEW)

# All complete instructions in EXTRA and TEST_OR are held out, as are OLD.
EXTRA=(
  ("Now I call this a {}.","I want this one called {}.","That one is called {}.",
   "I name the one here {}.","This is now called {}.","Let this one be a {}.",
   "Now we call it {}.","Please call the one here {}."),
  ("Tell me the name of this one.","Can you tell what this is?","Which one do you see?",
   "What name did I give this one?","What did I call it?","What is this one named?",
   "Say what this one is.","Please tell me which one I am showing."),
  ("Could you find the {}?","Point to where the {} is.","Show where {} is.",
   "I want you to point at {}.","Find the one called {}.","Can you go to the {}?",
   "Touch the one called {}.","Find where {} is now."),
  ("Can you draw the {} for me?","I want to see a drawing of {}.","A picture of {} please.",
   "Could you sketch me a {}?","I would like you to paint {}.","Draw one picture of {}.",
   "Can you sketch {} from memory?","Please make me a drawing of {}."),
  ("I want a drawing of {a} {r} {b}.","Put the {a} {r} {b} for me.",
   "Can you make {a} {r} {b}?","Please draw a {a} {r} the {b}.",
   "Will you paint {a} {r} {b}?","I would like {a} {r} {b}.",
   "Make a drawing with {a} {r} {b}.","Show me a {a} {r} a {b}."),
  ("I am going to sketch {}.","I was thinking of a picture of {}.","Never draw the {}.",
   "I did not want you to paint {}.","No drawing of the {}.","I can paint a {}.",
   "Do not draw the one called {}.","Please don't point at {}."))
TEST_OR=("Draw the one you remember, {a} or {b}.","Draw {a} or {b}, the familiar one.",
       "Sketch whichever you know, {a} or {b}.","Of {a} and {b}, draw the one you remember.",
       "Please paint either {a} or {b}.","Draw either the {a} or the {b}.",
       "Make a picture of {a} or {b}.","I want you to draw whichever you know, {a} or {b}.")


def pattern(fmt):
    return " ".join(words(fmt.replace("{a}","aaaa").replace("{b}","bbbb")
                               .replace("{r}","rrrr").replace("{}","aaaa")))


BLOCKED={pattern(t) for batch in (*OLD,*EXTRA,TEST_OR) for t in batch}
MADE={pattern(t) for batch in (*TRAIN,EITHER) for t in batch}
assert not MADE.intersection(BLOCKED),MADE.intersection(BLOCKED)


def vocabulary():
    known=set(table())
    for fmt in (*sum(TRAIN,()),*EITHER,*START,*END,*PLAIN):
        for t in words(re.sub(r"[{][a-z]?[}]","",fmt)):
            known.add(key(chars(t)))
    assert all(key(chars(w)) in known for w in SHARED+KNOWN)
    return sorted(known)


@lru_cache(maxsize=1)
def exclude():
    terms=(*sum(TRAIN,()),*EITHER,*START,*END,*PLAIN,*sum(EXTRA,()),*TEST_OR)
    return frozenset(v for fmt in terms for v in words(fmt)) | set(excluded())


def rephrase(fmt,r):
    for _ in range(20):
        before=r.choice(START) if r.random()<.42 else ""
        after=r.choice(END) if r.random()<.42 else ""
        head=(before+" "+fmt[0].lower()+fmt[1:]) if before else fmt
        text=head[:-1]+" "+after+head[-1] if after else head
        if pattern(text) not in BLOCKED and len(words(pattern(text)))<=12 and len(text)<=59:
            return text
    return fmt


def speech(r,fmts,values,rel=None):
    for _ in range(30):
        fmt=rephrase(r.choice(fmts),r)
        if len(values)==2:
            q=fmt.format(a=values[0],b=values[1],r=rel)
        else:
            q=fmt.format(*values)
        if len(words(q))<=16 and len(q)<=80:
            return q
    raise ValueError("practice length")


def lesson(seed,n=PRACTICE):
    seen=set(exclude())
    r=random.Random(528827+seed)
    eye=random.Random(965089+seed)
    trials=[]
    for j in range(n):
        labels=[name(r,seen,False,r.randint(3,7)) for u in range(5)]
        take=r.choice((0,0,1,2,3,4))
        for i,c in enumerate(r.sample(KNOWN,take)):
            labels[i]=c
        a,b,c,d,e=labels
        row=[]
        scene=lambda:screen(r,[0,1,2])
        for j,q in enumerate(labels[:3]):
            row.append(event(speech(r,TRAIN[0],[q]),TEACH,scene(),j,q,terms=(q,)))
        i,j=r.sample(range(3),2)
        x,y=labels[i],labels[j]
        sample=lambda:screen(r,[i,j,3])
        row.append(event(speech(r,TRAIN[1],[]),ASK,sample(),i,x))
        row.append(event(speech(r,TRAIN[2],[x]),POINT,sample(),answer=x,find=i,terms=(x,)))
        row.append(event(speech(r,TRAIN[3],[x]),DRAW,answer=x,plan=[(4,i)],terms=(x,)))
        from glyph_world import RELATION
        for direction in r.sample(range(4),2):
            p,q=RELATION[direction]
            order=speech(r,TRAIN[4],[x,y],r.choice(REL[direction]))
            row.append(event(order,PLACE,answer=x,plan=[(p,i),(q,j)],terms=(x,y)))
        row.append(event(speech(r,TRAIN[1],[]),ASK,sample(),3))
        how=r.choice((POINT,DRAW))
        row.append(event(speech(r,TRAIN[2 if how==POINT else 3],[d]),how,
                         sample() if how==POINT else None,terms=(d,)))
        pair=r.choice(([x,d],[d,y]))
        row.append(event(speech(r,TRAIN[4],pair,r.choice(r.choice(REL))),PLACE,terms=pair))
        row.append(event(r.choice(CHAT+PLAIN).format(x),SILENT,sample() if r.random()<.5 else None))
        row.append(event(speech(r,TRAIN[5],[x]),SILENT,sample(),i if r.random()<.5 else None))
        for order in ([x,d],[d,x]):
            row.append(event(speech(r,EITHER,order),DRAW,answer=x,plan=[(4,i)],terms=order))
        if r.random()<.5:
            row.append(event(speech(r,EITHER,[d,e]),DRAW,terms=(d,e)))
        else:
            row.append(event(r.choice(PLAIN).format(y),SILENT,scene()))
        assert len(row)==LEARN and not set(labels)&set(SHARED)
        trials.append(row)
    return trials,np.stack([cards(eye,False) for _ in range(n)])

def panel(salt,style,n=N):
    if style in ("long","short","wording"):
        return previous(salt,style,n)
    examples,photos=previous(salt,"long",n)
    r=random.Random(salt+69313)
    for j in range(n):
        labels=r.sample(SHARED,5)
        for i in (j,j+n):
            row=examples[i]
            names=[row[u].answer for u in (0,1,2,13)]
            names.append(words(row[11].text)[row[11].role[0]])
            assert len(set(names))==5
            if style=="shared":
                for e in row:
                    for src,dst in zip(names,labels,strict=True):
                        e.text=re.sub(r"\b"+src+r"\b",dst,e.text)
                        if e.answer==src:
                            e.answer=dst
                assert not any(x in words(e.text) for e in row for x in names)
            elif style=="fresh":
                for t,e in enumerate(row):
                    if t==3:
                        continue
                    group={TEACH:0,ASK:1,POINT:2,DRAW:3,PLACE:4,SILENT:5}[e.command]
                    pattern=EXTRA[group][(j+t if group!=4 else j//4)%8]
                    args=[words(e.text)[v] for v in e.role if v>=0]
                    if t==4:
                        args=names[:1]
                    if group==4:
                        e.text=pattern.format(a=args[0],b=args[1],r=REL[j%4][(j//8)%3])
                    else:
                        e.text=pattern.format(*args)
                    indexes=[words(e.text).index(u) for u in args] if e.command!=SILENT else []
                    e.role=tuple(indexes+[-1]*(2-len(indexes)))
            else:
                raise ValueError("Unknown test")
        left,right=examples[j],examples[j+n]
        assert [e.text for e in left[:14]]==[e.text for e in right[:14]]
        for e in left+right:
            assert len(e.text)<=80 and len(words(e.text))<=16
    return examples,photos


def decision(salt,kind,n=K):
    assert kind in DECISIONS
    r=random.Random(salt+492391)
    eye=random.Random(salt+70489)
    seen=set(exclude())
    halves=[[],[]]
    toy=EITHER if kind!="unseen" else TEST_OR
    silhouettes=[]
    for j in range(n):
        labels=[name(r,seen,True,r.randint(8,12)) for _ in range(6)]
        a,b,c,d,e,f=r.sample(SHARED,6) if kind=="borrowed" else labels
        silhouettes.append(cards(eye,True))
        teach=screen(r,[0,1,2])
        first=screen(r,[0,2,3])
        second=screen(r,[1,2,3])
        agree=toy[j%len(toy)]
        order=agree.format(a=a,b=b)
        reverse=agree.format(a=b,b=a)
        unknown=agree.format(a=e,b=f)
        for w in (0,1):
            word=[a,b][w]
            row=[event("This is a "+word+".",TEACH,teach,w,word,terms=(word,)),
                 event("Call it "+c+".",TEACH,first,2,c,terms=(c,)),
                 event("I call this "+d+".",TEACH,second,3,d,terms=(d,)),
                 event("Hello.",SILENT),
                 event(order,DRAW,answer=word,plan=[(4,w)],terms=(a,b)),
                 event(reverse,DRAW,answer=word,plan=[(4,w)],terms=(b,a)),
                 event(unknown,DRAW,terms=(e,f))]
            halves[w].append(row)
        assert [e.text for e in halves[0][-1][1:]]==[e.text for e in halves[1][-1][1:]]
    img=np.stack(silhouettes)
    return halves[0]+halves[1],np.concatenate([img,img])


if __name__=="__main__":
    torch.set_num_threads(1)
    for s in SALTS:
        for t in STYLES:
            batch=package(*panel(s,t))
            print("paired",s,t,digest(*batch))
        for t in DECISIONS:
            batch=package(*decision(s,t))
            assert not batch.rgb[:,4:].any()
            assert torch.equal(batch.ids[:N,1:],batch.ids[N:,1:])
            assert not torch.equal(batch.picture[:N,4],batch.picture[N:,4])
            print("choose",s,t,digest(*batch))
    print(len(vocabulary()),"ordinary words")
