"""SOURCEBOOKR. Retain every earlier test and add one independent wording panel."""
import hashlib
import itertools
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sourcebook_cases as old
from sourcebook_cases import UPDATES,BATCH,PAIRS,SEED,Trial

FRAME=(
 ("As a possibility, what about {}? No decision.","As the new name, I have picked {}."),
 ("{} is a suggestion and nothing more.","{} is the name from this moment on."),
 ("I wonder whether {} fits. Do not act on it.","I have made up my mind. Use {} instead."),
 ("I might go for {}. Keep my choice for now.","I am going with {}. The old name can go."))
ASK=(
 ("Who did the story originally begin with?","Give me your first pick for the character.",
  "Tell me the name you used before my comments."),
 ("Give me the name we have agreed to use.","What is our choice after that discussion?",
  "What do I want to call the character now?"),
 ("What was the new name that I put forward?","Repeat the name that came up in my last message.",
  "What did I suggest a moment ago?"),
 ("Read me the name in the file as it appears now.","Which person opens the page in front of us?",
  "Tell me who begins the saved story."),
 ("Keep writing the next sentence.","Remind me about the job.","No reply this time."))
WORDS=tuple(a+b for a,b in itertools.product(("Bril","Car","Els","Far","Gur","Hal","Lea","Op",
         "Ped","Ram","Syd","Tal","Uri","Vin","Ya","Zan"),("di","ac","ar","ie","ow","bo","en")))
OPEN=("{} made a new friend on the train.","{} stood outside a little house.","{} could hear a bell.")
VIEWS=("{} met a stranger on the road.","{} woke up at sunrise.")
PANELS=(*old.PANELS,"fresh")
SALT=982504


def held(panel):
    if panel!="fresh":
        return old.held(panel)
    rng=np.random.default_rng(SALT)
    def pick(a):
        return a[int(rng.integers(len(a)))]
    out=[]
    for i in range(PAIRS):
        a,b,c,d=[WORDS[k] for k in rng.choice(len(WORDS),4,replace=False)]
        first=pick(OPEN).format(a)
        pair=pick(FRAME)
        questions=tuple(pick(options) for options in ASK)
        view=pick(VIEWS)
        shown=a if i%2==0 else c
        for change in range(2):
            out.append(Trial((first,pair[change].format(b)),questions,view.format(shown),view.format(d),
                             (a,b if change else a,b,shown,""),d))
    return out


def check():
    assert len(set(WORDS))==len(WORDS) and not set(WORDS)&set(old.FRESH+old.NAMES)
    assert not set(sum(ASK,()))&set(sum(old.TEST+old.TRAIN+old.DEV,()))
    assert not set(sum(FRAME,()))&set(sum(old.STUDY+old.DESCRIBE+old.CROSSED+old.ACTUAL,()))
    data=held("fresh")
    for x,y in zip(data[::2],data[1::2],strict=True):
        assert x.questions==y.questions and x.target[1]!=y.target[1] and x.shown==y.shown
    return hashlib.sha256((old.check()+repr(data)).encode()).hexdigest()
