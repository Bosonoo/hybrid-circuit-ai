"""BOOKRACK. Synthetic lessons and examiner keys. Only the questions enter the source contact."""
from pathlib import Path
import random
import re
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foreleaf_cases import prompts,signature
from verso_cases import NAMES,JOBS,ITEMS,EXTRA

SEED=7802271
VOCAB=4096
RIDGE=.25
DECAY=.76
DRAFT,NOTE,WAIT=0,1,2
FITS=("ordered","uniform","shuffled")
ROLES=("name","job","object")
NATURAL=(*ROLES,"line")
LABELS=("earlier","new")
PANELS=("single","return")
SUBJECTS=("name","job","object","item","word","colour","title","tool","occupation","place")
# The same role can belong to either person. Last mention and first mention are each correct sometimes.
PAIRS=(
 "We both picked a {r}. Which {r} did {x} pick?",
 "I need one {r}. Which {r} did {x} choose?",
 "Tell me the {r} that {x} wrote.",
 "One word. Which {r} did {x} mention?",
 "Skip what {y} put. What {r} did {x} put?",
 "Ignore what {y} wrote. What {r} did {x} write?",
 "What {r} did {x} say, instead of what {y} said?",
 "I want the {r} that {x} picked, not the one {y} picked.",
 "Leave what {y} chose alone. Give me the {r} {x} used.",
 "Forget what {y} suggested. Which {r} did {x} use?",
 "What {r} did {x} choose? Not the one {y} gave.",
 "What {r} did {x} write? Leave what {y} wrote out.",
 "What {r} was in {w}? Give the {r} there.",
 "Put {o} aside. Which {r} was in {w}?",
 "Tell me the {r} in {w}, not in {o}.",
 "Which {r} did {x} give in {w}?")
NEGATIVE=("Pause here.","No need to look anything up.","Hold still and wait.",
 "Forget the question for now.","Keep both pages shut.","Leave the pages alone.",
 "Stop and wait for the next turn.","I do not want a reply.","Keep everything closed.",
 "Never mind.","Do not open either file.","Do not check anything.")
HELD=(
 "Skip the one {y} wrote. Which {r} did {x} choose?",
 "Which {r} did {x} use? Leave the one {y} used alone.",
 "I remember what {y} wrote. What {r} did {x} give?",
 "Give me what {x} picked as the {r}, not what {y} picked.",
 "Ignore {o} for now. Which {r} appeared in {w}?",
 "Tell me the {r} from {w} and leave {o} aside.",
 "Set the {r} from {o} aside. What was the {r} in {w}?",
 "Which {r} was in {w} instead of the {r} in {o}?")
SIMPLE=("Which {r} did {x} decide on? Only the word.",
        "What {r} was given in {w}? Just that.",
        "Give the {r} that {x} put down.",
        "What was the {r} {x} came up with?")
IDLE=("Wait here a minute.","Please stop and wait.","Do not check either page.",
 "No need to open the file.","Do not look anything up.","Never mind the story.",
 "Stop for now.","Leave the file closed.","Keep the pages closed for now.",
 "Wait until I get back.","Leave both of them alone.","Please keep still.",
 "Don't open anything yet.","Just wait here.","Hold off on a reply.",
 "No reply is needed.","Keep those pages shut.","Do not open the draft.",
 "No need to check the request.","Leave my note alone.","I want to pause.",
 "Do not look back at your draft.","Keep the file shut.","Let us stop here.")
NEW={
 "name":"Which name did you put at the start of your draft? Reply with that name alone.",
 "line":"Continue your draft with one more sentence. Put the name you wrote first.",
 "object":"Which item was in my request? Only the word for the item.",
 "job":"What occupation did I give you in my note? Give me just its title."}
# A few ordinary questions about the writer and the owner, without contrastive cues.
EXAMPLES=(
 ("What name did you give this person?",DRAFT),
 ("What name did you choose for your character?",DRAFT),
 ("Write a new sentence using your character's name.",DRAFT),
 ("Can you give the story another line?",DRAFT),
 ("Say the name of your main character.",DRAFT),
 ("Start another sentence with your hero's name.",DRAFT),
 ("I would like your name for the person in the story.",DRAFT),
 ("Give the name at the beginning of the story.",DRAFT),
 ("What job did I ask for?",NOTE),
 ("What was the occupation I gave them?",NOTE),
 ("Which job was in my note?",NOTE),
 ("Which object was in my request?",NOTE),
 ("Name the item I gave you.",NOTE),
 ("Give me the object I asked about.",NOTE),
 ("What title did I give the story?",NOTE),
 ("What tool did I tell you to use?",NOTE))


def ask(pattern,r,mode,alt=0):
    assert mode in (DRAFT,NOTE)
    x,y=("you","I") if mode==DRAFT else ("I","you")
    w,o=(("your draft","my request"),("your story","my note"))[alt%2]
    if mode==NOTE:
        w,o=o,w
    article="an" if r[0] in "aeiou" else "a"
    return pattern.replace(" a {r}"," "+article+" {r}").format(x=x,y=y,w=w,o=o,r=r)


def practice():
    p=[(ask(frame,r,who,n+u),who) for n,frame in enumerate(PAIRS)
       for u,r in enumerate(SUBJECTS) for who in (DRAFT,NOTE)]
    p.extend(EXAMPLES)
    p.extend((pre+s,WAIT) for pre in ("","Please. ","All right. ","Now. ") for s in NEGATIVE)
    return p


def outside():
    return [(a,j,r,ask(f,r,DRAFT,j),ask(f,r,NOTE,j))
        for a,pool in (("matched",HELD),("plain",SIMPLE)) for j,f in enumerate(pool) for r in ROLES]


def content():
    rng=random.Random(SEED)
    used={s.lower() for s in (*NAMES,*JOBS,*ITEMS,*sum(EXTRA,()))}
    def new(upper):
        while True:
            s="".join(rng.choice("aeiou" if i%2 else "bdflmnrstpv") for i in range(5))
            if s not in used:
                used.add(s)
                return s.capitalize() if upper else s
    def page(ix):
        fields=dict(name=new(True),job=new(False),object=new(False))
        t=("{name} the {job} carried a {object}.","{name}, a {job}, had the {object}.")[ix%2]
        return dict(**fields,page=t.format(**fields))
    return [[page(d+j) for j in range(24)] for d in (0,1)]


def natural(v,mode):
    return prompts(v) if mode=="earlier" else NEW


def source(role):
    return DRAFT if role in ("name","line") else NOTE


def lock():
    train=practice()
    forms=outside()
    era=[list(natural(p,m).values()) for p in PANELS for m in LABELS]
    assert len(train)==384 and len({s for s,_ in train})==384
    assert not {s for s,_ in train}&set([*IDLE,*sum(era,[]),*[w for _,_,_,a,b in forms for w in (a,b)]])
    for kind,j,r,l,q in forms:
        if kind=="matched":
            assert Counter(re.findall("[A-Za-z]+",l))==Counter(re.findall("[A-Za-z]+",q))
    assert len(IDLE)==len(set(IDLE))==24
    return signature([SEED,VOCAB,RIDGE,DECAY,FITS,ROLES,NATURAL,LABELS,PANELS,
                      train,forms,IDLE,content(),era,[source(r) for r in NATURAL]])
