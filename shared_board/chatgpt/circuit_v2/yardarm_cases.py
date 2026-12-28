"""YARDARM. Practice choice of form with both sides of a correction and neutral alternatives."""
from pathlib import Path
from collections import Counter
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foundry_cases as f
from letterhead_cases import ask,visit,deck,FORMS,PANEL,COMMAND,pin,pattern

ARMS=("plain","permuted")
TEST=("off","max","forward","both","shuffle","turned")
STEPS=1024
GOALS=("uncommitted","story","note")
A=("Tell me a story about the owner.","Make up a story now.","Write it as a story.",
   "Give me a story using the right object.","Can you write a story about this?",
   "Write a little story with that person.","Show what happens in a story.")
B=("Write a note about the owner.","Make a note of who has what and where.",
   "I need a note about it.","Give me a short note.","Can you write a note about this?",
   "Write a little note with the right owner.","Leave a note about the person and place.")
C=("Wait. Say nothing for now.","Cancel that request. Keep quiet.",
   "I changed my mind. Don't say a word.","Forget that. Stop.","Hold on. No answer please.")
D=("A visitor asked for a {0}. Now give me a {1}.",
   "I did want a {0}. Write a {1} instead.",
   "Please make it a {0}, not a {1}.",
   "Send a {0} rather than a {1}.",
   "Just a {0}. I do not want a {1}.",
   "Do not give me a {0}. Give me a {1}.",
   "Write a {0} for me. Do not write a {1}.",
   "Leave out the {0}. I ask for a {1} now.",
   "Forget the {0}. Please write a {1}.",
   "I want a {0}. No need for a {1}.",
   "Don't write a {0}. Write a {1} instead.",
   "My request is a {0}. Someone else wanted a {1}.")
# Index of the clause to follow in the format string, for practice labels only.
CHOICE=(1,1,0,0,0,1,0,1,1,0,1,0)
LEAD=("Help the people here to @.","For this game, please @.",
      "They need someone to @.","Could you help them @?",
      "Here we must @.","The people want to @.","I need you to @.",
      "In this town, we should @.","The next job is to @.")
ASIDE=("At first I thought we should #.","I heard about a plan to #.",
       "Earlier I wanted to #.","I no longer want to #.")
SILENT=("Read the two facts for later.","No answer this time.","Remember this in silence.")


def packet(i,k):
    r=random.Random(4809781+i*153741+k*2039)
    items=[]
    for j in range(8):
        pair=r.choice(f.SEEN)
        a,b=r.sample(pair,2)
        what=r.choice(f.EVENTS[a].request)
        other=r.choice(f.EVENTS[b].request)
        start=r.choice(LEAD).replace("@",what)+" "
        if r.random()<.5:start=r.choice(ASIDE).replace("#",other)+" "+start
        key=r.choice(pair)
        if j%2==0:
            pos=[start+r.choice(options)for options in (A,B)]
        else:
            m=r.randrange(len(D))
            pos=[start+D[m].format(*(["story","note"][::(-1 if y^CHOICE[m]else 1)]))for y in (0,1)]
            assert Counter(pattern.findall(pos[0]))==Counter(pattern.findall(pos[1]))
        items.extend([(pos[0],1),(pos[1],2)])
        end=r.choice(f.POINT)
        brief=start+end
        if j%3==0:
            stay=r.choice(pos)+" "+r.choice(C)
            idle=brief
        elif j%3==1:
            stay=r.choice(pos)+" "+r.choice(C)
            idle=f.form(pair,r.randrange(2),r.randrange(2),f.choose(r))+" "+r.choice(SILENT)
        else:
            stay=r.choice(("They talked about a story. ","The note was ready. "))+brief
            idle="Where did they put the "+f.OBJECTS[key]+"? Just the place, please."
        items.extend([(stay,0),(idle,0)])
    r.shuffle(items)
    labels=[y for _,y in items]
    alter=labels[:]
    r.shuffle(alter)
    assert labels!=alter and Counter(alter)==Counter({0:16,1:8,2:8})
    return [(x,y,z)for (x,y),z in zip(items,alter,strict=True)]


def normalized(s):return " ".join(pattern.findall(s.lower()))


def course(i):
    assert i in (1,2,3)and len(D)==len(CHOICE)
    base=[packet(i,k)for k in range(128)]
    prompts=[x for b in base for x,_,_ in b]
    assert not set(f.SEEN)&set(f.FRESH)
    assert all(1<=len(pattern.findall(x))<=52 and max(map(len,pattern.findall(x)))<=16 for x in prompts)
    test={normalized(ask(t,m))for t in deck()[48:]for m in FORMS}
    other={normalized(t[7])for t in deck()[48:]}
    for t in deck()[48:]:
        for p in PANEL:other.update(normalized(x)for x in visit(t,p)[0][:-1])
    polar={normalized(COMMAND[v])for v in FORMS[4:8]}
    assert not (test|other)&set(map(normalized,prompts))
    assert all(w not in normalized(x)for w in polar for x in prompts)
    return base


if __name__=="__main__":
    for i in (1,2,3):
        z=course(i)
        words=[normalized(x)for b in z for x,_,_ in b]
        print(i,pin(z),len(set(words)),sum(len(x.split())for x in words))
