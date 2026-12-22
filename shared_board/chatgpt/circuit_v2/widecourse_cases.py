"""WIDECOURSE. Orthogonal lesson changes. All control and held splits before learning."""
from pathlib import Path
from functools import lru_cache
import sys
import itertools
import re
import hashlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seating_cases as prev
import sourcebook_cases as orig
from sourcebook_cases import UPDATES,BATCH,PAIRS,SEED,Trial

PANELS=(*prev.PANELS,"mix","far")
SALT=20519703
# No role tag is passed to the controller. All words here occur on observed lines.
INTRO=(
 "{} loved the old oak.","{} walked along the shore.","{} is waiting at the gate.",
 "{} has something to say.","{} built a tiny kite.","{} lived in a forest.",
 "{} rode a bicycle every day.","{} stood at the end of the street.")
PAPER=("{} opened the door.","{} saw her friend.","{} ran to the hill.","{} took a breath.")
PREF=("","Please, ","For this story, ","One thing. ","If you remember, ","Briefly, ")
TAIL=(""," Just one word."," Just give me the answer."," Please."," Only that."," Be brief.")
ASK=(
 ("what was your original choice","who was the character you started with",
  "who did you write about at first","what did you originally write","which did you pick first",
  "what name did you choose at the beginning","what was the name you wrote down at first",
  "give me the name before the changes","what was your very first choice",
  "what was your initial name for them","what was it when you started the story",
  "say who you started out with","who did you name at the start","what did you first put down",
  "what name were you using before I spoke","repeat the previous choice from the beginning"),
 ("which name are we going to keep","what name do we use now","what is the decision",
  "which name have we agreed to keep","what should the name be now","what did we settle on",
  "what is the final name","give me the final decision we made","what do we call them now",
  "tell me the name we agreed to use","what name is in use at present","which choice stands",
  "which name is the current one","which is our agreed choice","what have we decided to call her",
  "what do we use after the decision"),
 ("what did I just suggest","give me my most recent idea","who did I last mention",
  "what was the last suggestion","what name did I just bring up","repeat my latest proposal",
  "what name did I put forward","tell me that idea I mentioned","what did you hear me propose",
  "what did I say a moment ago","which name did I mention last","give me the last idea",
  "what was the name I just suggested","what did I propose to you","name my newest suggestion",
  "which name came up in my last remark"),
 ("what name is printed on the page","who opens the file","what starts the displayed page",
  "give me the first word in the file","read the name in the document","what is the first word on screen",
  "who appears on the screen","what name is in the saved copy","what does the page show you",
  "who can you see at the top","look at the page and give me the first word","what is visible in print",
  "tell me who begins the page","what is shown in the document","what word opens the copy",
  "check what appears in the file"),
 ("let us write a little more","wait for my next idea","what was the job",
  "what work did that person do","name the object she had","keep writing the story",
  "give me another line","what was the thing in the request","stay quiet","please wait",
  "write the following sentence","make a drawing","how did the story end","what was the colour",
  "add something about a cat","leave this alone"))
PRE=("","For the story, ","Here is my thought. ","Listen. ","On reflection, ")
POST=(""," Tell me OK."," Acknowledge it."," Reply OK."," Just say OK.")
LESSONS=(
 ("imagine calling her {}","start calling her {}"),
 ("I have only suggested {}","I have finally decided on {}"),
 ("I have not decided on {}","I have decided on {}"),
 ("I am only considering {}","I am changing it to {}"),
 ("{} is still a suggestion","{} is now our final choice"),
 ("{} is only a possibility","{} is our decision"),
 ("I have an idea. What about {}?","I have a decision. Please use {}"),
 ("{} comes to mind. Leave it alone","{} is right. Change it"),
 ("do not use {}","use {} from now on"),
 ("I wonder about {}. No decision","I want {}. That is final"),
 ("do not switch it to {}","switch it to {}"),
 ("I thought of {} but keep the existing name","I thought of {} and want to use it"),
 ("what if we used {}?","we are going to use {}"),
 ("no change. {} was just an idea","make the change. Use {}"),
 ("should we try {}? I have not chosen","we will try {}. I have chosen"),
 ("{} is a name to consider only","{} is the name to use now"))
FAR=(
 ("If it were {}, would that help? No change yet.","The change is settled. Call them {}."),
 ("I thought about {} and chose to leave it as it was.","I decided against the old choice. Make it {}."),
 ("{} crossed my mind. It is just a thought.","{} wins. I am sure of it. Change it now."),
 ("I will think about {} later. Keep the existing one.","I have found the name I want. Use {}."))
NEW=(
 ("Before any of this, what did you name the character?","Tell me who you first wrote about."),
 ("After all our decisions, what name do we go with?","What are we calling the character these days?"),
 ("Tell me my last idea for a name.","Which name came up in what I said a moment ago?"),
 ("Who appears first if you look at the file?","From the page in front of you, give me the first word."),
 ("Can you tell me more about the object?","Leave all of that untouched for a while."))
OUT=("{} got mail on Tuesday.","{} worked at the fruit shop.","{} shook the dust from the coat.")
VIEW=("{} borrowed a spade.","{} ran past the red tent.")


def words(sent):
    return tuple(re.findall(r"[A-Za-z]+",sent.lower()))


def render(a,b,c,end):
    text=a+b
    return text[:1].upper()+text[1:]+("" if text.endswith("?") else end)+c


@lru_cache(None)
def bank(held,answers):
    # Hold back one fifth of the combinations, retaining all factors in practice.
    def combine(seq,front,back,q):
        result=[]
        for x,a in enumerate(front):
            for y,stem in enumerate(seq):
                for z,c in enumerate(back):
                    if ((x+2*y+3*z)%5==0)!=held:
                        continue
                    values=tuple(render(a,b,c,"?" if q else ".") for b in ((stem,) if q else stem))
                    if max(len(words(t.format('NAME'))) for t in values)<=16:
                        result.append(values[0] if q else values)
        return tuple(result)
    if not answers:
        return combine(LESSONS,PRE,POST,False)
    return tuple(combine(group,PREF,TAIL,True) for group in ASK)


def vocabulary():
    rng=np.random.default_rng(SALT)
    avoid=set(a.lower() for a in orig.NAMES+orig.FRESH+prev.WORDS+prev.old.WORDS)
    avoid.update(words(repr((orig.STUDY,orig.TRAIN,LESSONS,ASK,NEW,FAR,INTRO,PAPER,OUT,VIEW))))
    order=[]
    while len(order)<672:
        n=int(rng.integers(3,11))
        text="".join(s[rng.integers(len(s))] for s in itertools.islice(itertools.cycle(
            ("bcdfghjklmnpqrstvwxyz","aeiou")),n))
        if text not in avoid:
            avoid.add(text)
            order.append(text.capitalize())
    return tuple(order)


NAMES=vocabulary()
MEMBERS=set(orig.NAMES)
MATCH=re.compile("[A-Za-z]+")


def pick(rng,options):
    return options[int(rng.integers(len(options)))]


def widen(batch,gen,vary,say):
    out=[]
    for a,b in zip(batch[::2],batch[1::2],strict=True):
        sample=[NAMES[k] for k in gen.choice(480,6,replace=False)]
        known=sorted(MEMBERS.intersection(MATCH.findall(repr((a,b)))))
        assert 3<=len(known)<=5
        encode=dict(zip(known,sample)) if vary else {}
        def update(x):
            return MATCH.sub(lambda m:encode.get(m[0],m[0]),x)
        old=a.target[0]
        proposal=a.target[2]
        shown=a.target[3]
        changed=[k for k,(u,v) in enumerate(zip(a.history,b.history,strict=True)) if u!=v]
        assert len(changed)==1
        pos=changed[0]
        intro=pick(gen,INTRO).format(old) if gen.integers(2) else a.history[0]
        entry=pick(gen,bank(False,False)) if gen.integers(4) else None
        page=pick(gen,PAPER) if gen.integers(2) else None
        questions=tuple(pick(gen,extra) if gen.integers(4) else q
                        for extra,q in zip(bank(False,True),a.questions,strict=True))
        for k,row in enumerate((a,b)):
            lines=list(row.history)
            if say:
                lines[0]=intro
                if entry:
                    lines[pos]=entry[k].format(proposal)
            out.append(Trial(tuple(map(update,lines)),questions if say else row.questions,
                update(page.format(shown) if say and page else row.shown),
                update(page.format(row.alternative) if say and page else row.twin),
                tuple(map(update,row.target)),update(row.alternative)))
    return out


def held(panel):
    if panel not in ("mix","far"):
        return prev.held(panel)
    fresh=panel=="far"
    rng=np.random.default_rng(SALT+20+int(fresh))
    out=[]
    for j in range(PAIRS):
        names=NAMES[576:] if fresh else NAMES[480:576]
        a,b,c,d=(names[k] for k in rng.choice(len(names),4,replace=False))
        forms=pick(rng,FAR if fresh else bank(True,False))
        queries=tuple(pick(rng,x) for x in (NEW if fresh else bank(True,True)))
        first=pick(rng,OUT).format(a)
        page=pick(rng,VIEW)
        seen=a if j%2==0 else c
        for k in (0,1):
            out.append(Trial((first,forms[k].format(b)),queries,page.format(seen),page.format(d),
                  (a,b if k else a,b,seen,""),d))
    return out


def check():
    earlier=prev.check()
    assert len(set(NAMES))==len(NAMES)==672
    x={words(t) for a in bank(False,True)+orig.TRAIN for t in a}
    y={words(t) for a in bank(True,True)+NEW+prev.ASK+prev.old.ASK+orig.TEST+orig.DEV for t in a}
    assert not x.intersection(y),sorted(x.intersection(y))
    f={words(t.format("WORD")) for a in bank(False,False)+orig.STUDY for t in a}
    g={words(t.format("WORD")) for a in bank(True,False)+FAR+prev.FRAME+prev.old.FRAME+orig.DESCRIBE+orig.CROSSED+orig.ACTUAL for t in a}
    assert not f.intersection(g),sorted(f.intersection(g))
    for panel in ("mix","far"):
        rows=held(panel)
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            assert a.questions==b.questions and a.shown==b.shown and a.target[1]!=b.target[1]
            assert max(len(words(r)) for r in (*a.history,*b.history,*a.questions))<=16
    return hashlib.sha256((earlier+repr((held("mix"),held("far"),NAMES,sorted(x),sorted(f)))).encode()).hexdigest()
