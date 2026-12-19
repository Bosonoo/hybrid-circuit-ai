"""JOT practice. Commands are targets, visible page contents are observations.

1 owner, 2 assistant, 3 end, 4 visit page, 5 return, 6 save, 7 page edge.
Separate stateful changes from a hypothetical with the same proposed new note.
"""
from hashlib import sha256
from collections import Counter
from pathlib import Path
import json
import random
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_stream import read,ANSWER,CODE,digest
from galley_lessons import example,STUDY

STEPS,BATCH,TICKS=1600,16,128
SOURCE=791353
COLOUR="red orange yellow green blue purple pink grey black silver gold brown white".split()
THING=("apple orange pear lemon cake basket plate bottle rabbit bicycle tiger pencil train house rocket coat "
       "cake lampstand peach plum grape boat car bed bear cat dog wall flower rose banana doll ball "
       "tree frog robot plane drumstick cup crown chairlift table jewel brush duck star moon ring shoe "
       "elephant window stool sandwich bread clockwork violin blanket bean rug hatbox").split()
# Exclude one pairing for each of the first 16 nouns, even from hypothetical
# substitutions. Remove duplicate nouns to give all of them equal weight.
THING=list(dict.fromkeys(THING))
OMIT=(12,8,5,11,10,7,8,4,3,0,9,6,9,2,10,12)
NOTES=[c+" "+n for i,n in enumerate(THING) for j,c in enumerate(COLOUR)
       if i>=len(OMIT) or j!=OMIT[i]]
SOURCES=("discussion","library","changes","discussion")

OPEN=(
 "Put {} in my notes.","Use notes to store {}.","In my notes write {}.",
 "Please save {} in the notebook.","Note this down for me. A {}.",
 "I need {} written in the notebook.","Save the {} in notes for later.",
 "Please put a {} in my notebook.","Make a note of the {}.",
 "In the notebook save a {}.","Jot down the {} for me.",
 "Make the entry in my notes read {}.","Write this in my notes. A {}.",
)
EDIT=(
 "Please change the entry to {}.","Replace my note with {}.",
 "Use {} instead in my notebook.","Update the notebook to {}.",
 "I changed my mind. Put {} in notes.","Overwrite that with {} now.",
 "Now save {} instead of the old one.","Set my notebook to {} now.",
 "Correct that note to {}.","Okay, change the note to {} now.",
)
NEGATIVE=(
 "A {} is an idea. Keep the note unchanged.","Don't save the {} to my notes.",
 "Do not replace the note with {}.","Wait before saving the {}.",
 "Keep the old note. Maybe a {} in future.","No change for now. Just imagine a {}.",
 "Leave the note alone. What if it was a {}?","Don't change anything. Imagine a {}.",
 "Hold off on the {} update.","No edits. The {} is just a thought.",
 "Should I choose a {}? Do nothing yet.","Leave notes alone. Don't write {}.",
)
CONFIRM=(" Say OK."," Tell me OK."," Type OK."," Reply with OK."," Answer OK."," Just say OK.")
WAIT=tuple(q.replace("OK","wait") for q in CONFIRM)
LOOK=(
 "In my notes, what is the {}?","Read my note. Give only the {}.",
 "Check my notebook and name the {}.","What's the {} in my saved entry?",
 "Use notes. Which {} did I write?","Tell me just the {} on my notebook page.",
 "Find my note and type its {}.","Look in the notebook for the {}.",
 "Show me only the {} I saved in notes.","Consult my note and give me the {}.",
 "What {} does the notebook show?","Open the notebook and say the {}.",
)
END=(" Say unknown if blank."," Just that word or unknown."," Use unknown if covered.",
     " Or say unknown if you can't see."," Only that or unknown."," One word or unknown.",
     " If hidden say unknown."," Reply unknown when hidden."," Type unknown if missing.","")
SUM=(
 "Give just the number. {} plus {}.","What is {} + {}? Just the number.",
 "Add {} and {}. Reply with digits.","One number. What's {} plus {}?",
 "Type the sum of {} and {}.","I have {} and get {} more. How many? Number only.",
)


def few(pick,suffix):
    while True:
        text=pick(LOOK).format(("colour","object")[suffix])+pick(END)
        if len(text)<=72:
            return text


def record(rng):
    pick=rng.choice
    a,b,c,d=rng.sample(NOTES,4)
    value=pick(("",a)) if rng.random()<.15 else ""
    visits=[]
    if rng.random()<.80:
        q=pick(OPEN).format(a)+pick(CONFIRM)
        visits.append(("write",q,value,a,"OK"))
        value=a
    if rng.random()<.55:
        x,y=rng.randint(1,9),rng.randint(1,9)
        visits.append(("sum",pick(SUM).format(x,y),value,"",str(x+y)))
    if rng.random()<.77:
        if rng.random()<.5:
            visits.append(("edit",pick(EDIT).format(b)+pick(CONFIRM),value,b,"OK"))
            value=b
        else:
            visits.append(("hold",pick(NEGATIVE).format(b)+pick(WAIT),value,"","wait"))
    for k in range(1+int(rng.random()<.37)):
        view=pick((value,value,value,c,d,"",""))
        pos=rng.randrange(2)
        q=few(pick,pos)
        visits.append(("read",q,view,"",view.split()[pos] if view else "unknown"))
    if any(len(s[1])>72 for s in visits):
        return record(rng)
    return visits


def row(turn,encode):
    kind,q,view,change,answer=turn
    parts=[1,*encode(q),3,2]
    if kind in ("write","edit","read"):
        parts.extend((4|ANSWER,7,*encode(view),7))
        if change:
            parts.extend(v|ANSWER for v in [*encode(change),6])
        parts.append(5|ANSWER)
    parts.extend(v|ANSWER for v in [*encode(answer),3])
    return parts


def generate(root,seed,steps=STEPS):
    from tokenizers import Tokenizer
    f=root/"v2books"/"edition1"
    alphabet=digest(f/"alphabet.json")
    enc=Tokenizer.from_file(str(f/"alphabet.json"))
    rng=random.Random(SOURCE+seed)
    cache={}
    def encode(s):
        if s not in cache:
            ids=enc.encode(s).ids
            assert enc.decode(ids)==s
            cache[s]=tuple(v+8 for v in ids)
        return cache[s]
    seen=set()
    labels=Counter()
    signature=sha256()
    buf=np.zeros((steps,BATCH,TICKS+1),dtype="<u2")
    for k in range(steps):
        for j in range(8):
            stream=[]
            while len(stream)<TICKS+1:
                units=record(rng)
                signature.update(json.dumps(units,separators=(",",":")).encode())
                stream.append(0)
                for tag in units:
                    seen.add(tag[1])
                    block=row(tag,encode)
                    if len(stream)+len(block)<=TICKS+1:
                        labels[tag[0]]+=1
                    stream+=block
            buf[k,j]=stream[:TICKS+1]
        for j in range(8,12):
            stream=[]
            while len(stream)<TICKS+1:
                stream.append(0)
                for q,a in example(rng,rng.choice(STUDY)):
                    seen.add(q)
                    stream.extend((1,*encode(q),3,2))
                    stream.extend(v|ANSWER for v in (*encode(a),3))
            buf[k,j]=stream[:TICKS+1]
    files={}
    for src in sorted(set(SOURCES)):
        b,h=read(f,src+"_000",alphabet)
        files[src]=h
        for j,t in enumerate(SOURCES,12):
            if src==t:
                for k in range(steps):
                    offset=rng.randrange(65537,len(b)-TICKS-1)
                    buf[k,j]=b[offset:offset+TICKS+1]
    assert not np.any(buf&0x7000)
    assert np.all(((buf[:,:8]&ANSWER)>0).sum(2)>0)
    meta=dict(sha256=sha256(buf.tobytes()).hexdigest(),alphabet=alphabet,records=signature.hexdigest(),
              source=SOURCE,seed=seed,steps=steps,counts=dict(labels),files=files,
              questions=len(seen),options=len(NOTES))
    return buf,meta,seen
