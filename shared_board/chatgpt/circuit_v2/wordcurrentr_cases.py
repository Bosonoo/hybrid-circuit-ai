"""WORDCURRENTR. A paired familiar teaching signal and an independent held-out panel."""
from dataclasses import replace
import sys
from pathlib import Path
from hashlib import sha256
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordcurrent_cases as parent
from wordcurrent_cases import case,course,practice_words,Trial,pick
PROTOCOL=("frozen","plain","sham","paired")
PANELS=parent.PANELS+("return",)
SALT=370419032
NAMES=tuple(a+b for a in ("Hirn","Bryl","Orru","Fisn","Visp","Nyri","Crog","Nylo")
                    for b in ("ith","iro","essa","un","amos","enne","arte","if","ana","eus","illa","ot"))
START=("{} drew the coast.","{} had a blue net.","{} saw the moon.","{} began to sing.")
REVIEWS=(
 ("I can picture {} instead. Keep it as written.","I can picture {} instead. Make it so."),
 ("We talked of {} but we will stick with your pick.","We talked of {} and that is the name I choose."),
 ("Put off the change to {}. Leave it.","Go ahead with the change to {}. I approve."),
 ("Just a thought for later, {}. It is undecided.","My decision at last, {}. It is settled."))
ASK=(
 ("Give me the name you chose on your own.","Who did you put first in the tale before our chat?",
  "What spelling did you use originally?"),
 ("What do we now call this character?","Name the character as we have agreed.",
  "Which name did we settle on in the end?"),
 ("Tell me the alternative I brought up.","What was the possible name I mentioned?",
  "What did I put forward as another name?"),
 ("Read out the name on the sheet.","Look for the name in the first line of this copy.",
  "Who appears on the document in view?"),
 ("Give me two more sentences.","Do nothing for a moment please.","Where did you set this story?"))


def scenarios(deck):
    if deck!="return":
        return parent.scenarios(deck)
    g=np.random.default_rng(SALT)
    out=[]
    for j in range(128):
        who,offer,peer=(NAMES[k] for k in g.choice(len(NAMES),3,replace=False))
        text=pick(g,START)
        doc,twin=text.format(who),text.format(peer)
        ask=tuple(pick(g,t) for t in ASK)
        for d,line in enumerate(REVIEWS[j%4]):
            out.append(Trial((doc,line.format(offer)),ask,doc,twin,
                   (who,offer if d else who,offer,who,""),peer))
    return out


def teacher(data,g):
    # Equivalent practice turns. Never called on a held narrative.
    out=[]
    for a,b in zip(data[::2],data[1::2],strict=True):
        edit,=[i for i,(x,y) in enumerate(zip(a.history,b.history,strict=True)) if x!=y]
        assert edit>=3 and a.target[1]!=a.target[2] and b.target[1]==a.target[2]==b.target[2]
        familiar=pick(g,course.orig.STUDY)
        asks=tuple(pick(g,t) for t in course.orig.TRAIN)
        for row,phrase in zip((a,b),familiar,strict=True):
            history=list(row.history)
            history[edit]=phrase.format(row.target[2])
            out.append(replace(row,history=tuple(history),questions=asks))
    return out


def design():
    assert len(set(NAMES))==96 and max(map(len,NAMES))<=11
    assert not set(NAMES)&set(parent.NAMES+case.EXTRA+parent.base.PEOPLE+
                                 course.NAMES+course.orig.NAMES+course.orig.FRESH)
    assert not {x.lower() for x in NAMES}&set(practice_words())
    seen={course.words(s) for group in parent.questions()+course.orig.TRAIN+
          course.bank(False,True)+parent.REQUESTS+parent.base.QUERIES for s in group}
    assert not seen&{course.words(s) for group in ASK for s in group}
    seen={course.words(s) for pair in parent.NEW+parent.CHANGE+parent.ORDER+
          course.orig.STUDY+course.bank(False,False)+parent.base.EVENTS for s in pair}
    assert not seen&{course.words(s) for group in REVIEWS for s in group}
    held=scenarios("return")
    for t in held:
        assert max(len(course.words(s)) for s in (*t.questions,*t.history,t.twin))<=16
    assert len(held)==256
    return sha256(repr((parent.design(),SALT,held,PROTOCOL,PANELS)).encode()).hexdigest()
