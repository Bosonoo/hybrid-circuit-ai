"""DUPLEXR. Change the language of the lessons while holding all the answers fixed."""
import sys
from functools import lru_cache
import random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import duplex_cases as c
from duplex_cases import stamp,words,ORDER,ACTIONS,LEARN,TEST,SALT,FIELDS,PAIRKEYS

FITS=("questions","statements","joint","sham","plain")
ARMS=("base",*FITS,"off","cross")
PANELS=(*c.SETS,"blind")
FRESH=(
 "Etta Noel Doran Keira Nellon Nelia Dean Judy Bobbie Pam Isaacson Bina Ken Bert Iona Greta Rafael Matt Petra Rowan".split(),
 "scout keeper monarch foreman vet guide herder knight archer fireman chef fiddler maid king page queen prince mayor".split(),
 "watch shelf key cord jug anchor trumpet stoneware badge marble compass bucket nail sandal jar lamp parcel card picture whisk".split())
# These are all new answer words. Source statements and questions are generated in pairs.
PRE=("","Earlier, ","One day, ","Last winter, ","By the river, ","At noon, ")
VERBS=("owned","found","held","brought","lost","bought","picked up","took","used","was given")
FILL=("","young ","village ","local ","clever ")
END=(""," today"," one day"," at last"," outside")
PAT=(
 "{n} the {f}{j} {a} the {v}",
 "The {f}{j} called {n} {a} a {v}",
 "The {v} belonged to {n}, a {f}{j}",
 "{n}, our {f}{j}, {a} a {v}",
 "A {f}{j} named {n} {a} a {v}",
 "{n} {a} a {v} while working as a {j}",
 "A {v} lay beside the {f}{j} named {n}",
 "They met {n}, the {f}{j} with a {v}",
 "The {v} was carried by {n} the {j}",
 "It was {n} who {a} a {v}. This {j} was pleased",
 "The {f}{j}, {n}, {a} the {v}",
 "Near the {v} stood a {j} called {n}",
 "{n} is a {j}. They {a} the {v}",
 "{n} the {j} had a {v} at home",
 "A {f}{j} known as {n} {a} the {v}",
 "A {v} was all that {n} the {j} had")
QPRE=("","Tell me. ","Could you say this? ","Just one word. ","Please, ","Think. ")
QEND=(""," Nothing more."," Answer briefly."," Just one."," One word."," Tell me.")
QF=("Which {r} did you see in {s}?","Give me the {r} from {s}.",
    "Repeat the {r} in {s}.","What is the {r} given in {s}?",
    "Tell me about {s}. Which {r}?","For {s}, what was the {r}?",
    "I mean {s}. The {r}, please.","The {r} in {s}, in one word?",
    "From {s} tell me the {r}.","Just the {r} for {s}.")
SUBJECT=(("my written request","your first story"),("my own message","your own draft"),
        ("the original request","the finished story"),("the request I gave","the story you made"),
        ("my idea","your version"),("my first message","your latest draft"),
        ("what I requested","what you wrote"),("the message from me","the draft from you"))
BLIND=(
 "At the fair, {n}, a {j}, picked out a {v}.",
 "Carrying the {v}, {n} returned to work as a {j}.",
 "A {j} by the name of {n} took the {v} home.",
 "{n} was a {j} who came looking for a {v}.",
 "There was a {v} waiting for {n}, the {j}.",
 "On the road stood {n} the {j}, holding a {v}.",
 "A {v} fell near a {j} called {n}.",
 "{n}, a {j} from town, carried the {v} away.")
BQ=("All I need from {s} is the {r}.","Can I have just the {r} given by {s}?",
   "For {s}, which {r} appeared there?","Looking back at {s}, identify the {r}.")
BS=(("the request I first made","the draft you first made"),
    ("my starting idea","your story so far"),("my own request","your own story"))


def blind():
    rng=random.Random(SALT+1723)
    out=[]
    for j in range(TEST):
        records=list(zip(*(rng.sample(g,2) for g in FRESH)))
        forms=[BLIND[j%8].format(n=n,j=job,v=v) for n,job,v in records]
        asks=[BQ[(j//4)%4].format(s=BS[(j//3)%3][s],r=c.ROLES[j%3][a])
              for s in range(2) for a in range(3)]
        sham=rng.choice((-1,1))
        for flip in (0,1):
            out.append(dict(j=j,flip=flip,owner=forms[flip],page=forms[1-flip],asks=asks,
                       targets=list(records[flip]+records[1-flip]),sham=sham))
    return out


def alternative(j,trio):
    rng=random.Random(SALT+5629+37*j)
    n,job,v=trio
    form=rng.choice(PAT)
    body=form.format(n=n,j=job,v=v,a=rng.choice(VERBS),f=rng.choice(FILL))
    pre=rng.choice(PRE)
    post=rng.choice(END)
    if pre and body.startswith(("The ","They ","It ","Near ","A ")):
        body=body[0].lower()+body[1:]
    text=pre+body+post+"."
    return text if len(words(text))<=16 else body+"."


def query(j):
    rng=random.Random(SALT+5909+j*7)
    form=rng.choice(QPRE)+rng.choice(QF)+rng.choice(QEND)
    subjects=rng.choice(c.SOURCE+SUBJECT)
    roles=rng.choice(c.ROLES)
    return [form.format(s=subjects[s],r=roles[v]) for s in range(2) for v in range(3)]


@lru_cache(None)
def build(k):
    if k=="blind":
        return blind()
    if k in c.SETS:
        return c.build(k)
    assert k in FITS
    a=[]
    for old in c.build("practice"):
        x=dict(old)
        j=x["j"]
        if k!="questions" and (j//8)%4!=3:
            x.update(owner=alternative(j,x["targets"][:3]),page=alternative(j,x["targets"][3:]))
        if k!="statements" and (j//8)%4!=1:
            x["asks"]=query(j)
        a.append(x)
    return a


def count(r):
    return sum(len(words(x["owner"]))+len(words(x["page"]))+sum(len(words(q)) for q in x["asks"]) for x in r)


@lru_cache(None)
def check():
    assert set(sum(FRESH,[])).isdisjoint(sum(c.FRESH,[])+sum(c.PRACTICE,[]))
    assert build("joint")==build("plain")==build("sham")
    seen=set()
    questions=set()
    for m in FITS+("blind",):
        for j,row in enumerate(build(m)):
            if m!="blind":
                ref=c.build("practice")[j]
                assert (row["targets"],row["sham"])==(ref["targets"],ref["sham"])
                if m=="statements":
                    assert row["asks"]==ref["asks"]
                if m=="questions":
                    assert (row["owner"],row["page"])==(ref["owner"],ref["page"])
                seen.update((row["owner"],row["page"]))
                questions.update(row["asks"])
            for t in ORDER:
                assert len(words(row[t]))<=16
            for i,item in enumerate(row["targets"]):
                assert item in words(row[ORDER[i//3]])
                assert all(item not in words(q) for q in row["asks"])
    for r in build("blind"):
        assert r["owner"] not in seen and r["page"] not in seen and not set(r["asks"])&questions
    return stamp([c.check(),FITS,PANELS,ARMS,[build(k) for k in FITS+("blind",)]])
