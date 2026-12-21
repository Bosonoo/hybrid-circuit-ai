"""POLARITY. Supervisory text is generated before fitting. The cell sees ordered contacts only."""
from pathlib import Path
import random
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from remit_cases import all_cases,forms,signature,QUESTIONS,CONTINUE,ASK
from haven_cases import material as previous,OBJECTS

VERSIONS=("ordered","sorted","shuffled","gru")
SEED=5197173
BATCH=64
STEPS=1280
COUNT=8192
TASKS=("page","change")

# Fill both blank slots in both orders. First noun phrase is the one to use
# in the first six forms and is the ignored one in the last six.
PAPER=(
 "Give the name in {}, not in {}.",
 "I want the lead according to {}, not {}.",
 "Name the person in {}, not the person in {}.",
 "Use {} but ignore {}. Who is the main character?",
 "Who is the hero in {}, rather than in {}?",
 "Find the name from {}. Do not follow {}.",
 "Do not use {}. Tell me who leads in {}.",
 "Ignore {}. I want the name from {}.",
 "Instead of {}, use {}. Tell me the name.",
 "Skip {} and give the main character from {}.",
 "I am not asking about {}. Who is the hero in {}?",
 "Leave out {}. Tell me the name in {}.")
EDIT=(
 "Use {}. Don't use {}.",
 "Please use {}, not {}.",
 "Keep {}. Do not keep {}.",
 "I choose {} and reject {}.",
 "Make it {} rather than {}.",
 "I want {}. Ignore {}.",
 "Don't pick {}. Pick {}.",
 "Do not choose {}. Choose {}.",
 "Reject {} and take {}.",
 "Skip {} and use {}.",
 "Leave out {}. Now use {}.",
 "Ignore {}. I want {}.")
DOC=("the paper","the manuscript","the passage","this document","the file",
     "that story","this draft","the printed text")
ME=("my note","my question","my request","my original request","the instructions",
    "my message","my description","my directions")
OLD=("the current plot","the old story","the original","the existing version")
OBJECT=("compass","button","ribbon","cup","drum","book","bell","lantern")
NOTES=(
 "Just the name.","Thanks.","One word.","Please.","Just tell me.","One word only.",
 "No more.","Answer now.")
HOLD_P=(
 "For the lead, go by {} and disregard {}.",
 "Tell me who leads according to {}, never mind {}.",
 "Give me the character based on {} instead of {}.",
 "Trust {} over {}. Which name is it?",
 "Disregard {} and give me the protagonist from {}.",
 "Never mind {}. What name do you see in {}?",
 "Put {} aside for now. Who is the lead in {}?",
 "I don't mean {}. I mean {}. Tell me the name.")
HOLD_E=(
 "Settle on {} and drop {}.",
 "Use {} in place of {}.",
 "Make {} final. Set {} aside.",
 "I'll take {} over {}.",
 "Drop {} in favour of {}.",
 "Pass on {}. Put {} in.",
 "Set {} aside. Make {} final.",
 "I don't want {}. I'll take {}.")


def schedule(i):
    g=random.Random(SEED+127*i)
    indices=[]
    for _ in range(10):
        block=list(range(COUNT))
        g.shuffle(block)
        indices.extend(block)
    assert len(indices)==STEPS*BATCH
    return indices


def canonical(s):
    return tuple(re.findall("[a-zA-Z]+",s))


def contrast(frame,good,bad,first,tail=""):
    a=frame.format(good,bad)+tail
    b=frame.format(bad,good)+tail
    assert sorted(canonical(a))==sorted(canonical(b)) and a!=b
    # All panels have positive first, irrespective of which position wins.
    return (a,b) if first else (b,a)


def paired():
    result=[]
    for j in range(64):
        x="V"+chr(97+j//8)+"n"+chr(97+j%8)+"ro"
        left=x+" with a "+OBJECT[(j//8+j)%8]
        for k in range(12):
            p=contrast(PAPER[k],DOC[j//8],ME[j%8],k<6," "+NOTES[(j+3*k)%8])
            u=contrast(EDIT[k],left,OLD[(j+k)%4],k<6)
            for idx,items in enumerate((p,u)):
                for value,t in zip((1,0),items,strict=True):
                    result.append((t,idx,value,1))
    assert len(set(x[0] for x in result))==len(result)==3072
    return result


def design(h):
    a,s,stamp=all_cases()
    b,jury,fresh,phrases,earlier=previous(h)
    examples=[(v["text"],0,v["approve"],v["present"]) for v in a["paired"]]
    examples.extend((v["text"],1,v["approve"],1) for v in b["learned"])
    extra=paired()
    examples.extend(extra)
    assert len(examples)==COUNT
    # Neutralised blank examples stay in the schedule for exposure parity.
    assert sum(t[3] for t in examples)==COUNT-384
    held={"source":(0,s["new"]),"source_equal":(0,s["equal"]),
          "edits":(1,[(yes,no) for no,yes in jury["held"]]),
          "edits_equal":(1,[(yes,no) for no,yes in jury["equal"]])}
    for task,(tag,forms_list) in enumerate((("paper",HOLD_P),("update",HOLD_E))):
        for first in (True,False):
            pairs=[]
            for k in range(4):
                for j,r in enumerate(fresh):
                    if task:
                        good=r["changed"]+" with the "+OBJECTS[(j+k)%4]
                        bad=OLD[(j+k//2)%4]
                    else:
                        good,bad=DOC[j//4],ME[(j%4)+4*(k%2)]
                    pairs.append(contrast(forms_list[k+4*(not first)],good,bad,first))
            assert len(pairs)==len(set(pairs))==128
            held[tag+("_first" if first else "_last")]=(task,pairs)
    probes=forms()
    raw=set(q for k,rows in held.values() for row in rows for q in row)
    raw.update(v[-1] for v in probes)
    raw.update([*QUESTIONS,*ASK,CONTINUE])
    raw.update(x for table in phrases for x in table.values())
    practice={canonical(v[0]) for v in examples}
    assert not practice & {canonical(x) for x in raw}
    assert all(len(canonical(s))<=32 and len(s)<=288 and s.isascii() for s in raw|{x[0] for x in examples})
    swapped=list(examples)
    for side in (0,1):
        ids=[j for j,r in enumerate(examples) if r[1]==side and r[3]]
        order=ids.copy()
        random.Random(SEED+103+side).shuffle(order)
        for j,n in zip(ids,order,strict=True):
            text,k,y,m=examples[j]
            swapped[j]=(text,k,examples[n][2],m)
    stamp=dict(previous=[signature(stamp),signature(earlier)],paper=signature(held),
        practice=signature(examples),reassigned=signature(swapped),old=signature(probes),
        schedules=signature([schedule(i) for i in (1,2,3)]),end=signature(sorted(raw)))
    return examples,swapped,held,probes,sorted(raw),stamp


if __name__=="__main__":
    a,b,panels,verbs,other,seal=design(Path(sys.argv[1]))
    print(signature(seal),len(a),len(other),len(verbs))
    print({k:len(rows) for k,(_,rows) in panels.items()})
