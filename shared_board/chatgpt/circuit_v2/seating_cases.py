"""SEATING. Retain every earlier test and add one independent wording panel."""
import hashlib
import itertools
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sourcebookr_cases as old
from sourcebookr_cases import Trial,UPDATES,BATCH,PAIRS,SEED

FRAME=(
 ("Maybe {} would work. Leave the name unchanged.","Make the change. I want {}."),
 ("I nearly went with {} but let us stick to the existing name.","I made my choice. Switch it to {}."),
 ("{} came to mind, though I am keeping the old name.","{} is my settled choice. Please change it."),
 ("No, keep it. I was only imagining {}.","Use {}. I am sure."))
ASK=(
 ("Which name did you originally put in the story?","Go back to your very first choice. Who was it?"),
 ("What did we agree we are going to call the character?","Give me the choice we are keeping."),
 ("Which name did you hear from me most recently?","What was my latest suggestion for it?"),
 ("Tell me the opening name that appears on the page.","Look at the file and read its first word."),
 ("Who wrote the story?","Say nothing else, please."))
WORDS=tuple(a+b for a,b in itertools.product(("Bal","Amel","Er","Jos","Ilys","Hul","Ced","Tra",
           "Val","Wey","Pas","Kyr","Del","Una","Roz","Om"),("do","il","ora","ix","su","ool")))
OPEN=("{} found a hat beside the lake.","{} took the last seat on the bus.")
VIEWS=("{} loved winter.","{} met the teacher in town.")
PANELS=(*old.PANELS,"transfer")
SALT=18472837


def held(panel):
    if panel!="transfer":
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
    assert len(set(WORDS))==len(WORDS) and not set(WORDS)&set(old.old.FRESH+old.old.NAMES+old.WORDS)
    assert not set(sum(ASK,()))&set(sum(old.old.TEST+old.old.TRAIN+old.old.DEV+old.ASK,()))
    assert not set(sum(FRAME,()))&set(sum(old.old.STUDY+old.old.DESCRIBE+old.old.CROSSED+old.old.ACTUAL+old.FRAME,()))
    data=held("transfer")
    for x,y in zip(data[::2],data[1::2],strict=True):
        assert x.questions==y.questions and x.target[1]!=y.target[1] and x.shown==y.shown
    return hashlib.sha256((old.check()+repr(data)).encode()).hexdigest()
