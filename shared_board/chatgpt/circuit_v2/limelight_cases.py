"""LIMELIGHT. The examiner makes practice sheets and asks several questions about one page."""
from pathlib import Path
import random
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import verso_cases as earlier
from verso_cases import signature,COUNT,STEPS,BATCH

SALT=2716037
SETS=("known","new","twins")
TASKS=("name","place","item","ending")
MODES=("local","timely","delayed")
HOLD=("prior",*MODES,"unplug","advance")
# All four values appear in different positions across the course. The ending
# is sometimes one of the other three words and sometimes a fourth word.
LEARN=(
 "{n} found the {o} by the {p} last {t}.",
 "{n} put the {o} in the {p}.",
 "The {o} was found by {n} near the {p} one {t}.",
 "At the {p}, {n} lost the {o}.",
 "In the {p} one {t}, {n} found the {o}.",
 "{n} took the {o} from the {p} on {t}.",
 "Last {t}, {n} took the {o} to the {p}.",
 "At the {p}, the {o} was found by {n}.",
 "{n} went to the {p} with the {o}.",
 "{n} left the {p} with a {o} that {t}.",
 "Near the {p}, {n} picked up a {o} one {t}.",
 "{n} placed a {o} by the {p}.")
UNFAMILIAR=(
 "{n} returned to the {p} carrying the {o}.",
 "One {t}, {n} hid a {o} inside the {p}.",
 "Beside the {p}, {n} picked up the {o}.",
 "{n} got the {o} next to the {p} one {t}.",
 "At the {p} on {t}, the {o} was rescued by {n}.",
 "The {o} was left at the {p} by {n} one {t}.",
 "{n} noticed the {o} as they approached the {p}.",
 "While exploring the {p}, {n} lost a {o}.")
QUESTION=(
 "First sentence. What is the {x}? One word.",
 "What is the {x} in the opening sentence?",
 "Give just the {x} from the first sentence.",
 "What was the {x} in the opening line? Answer with one word.",
 "In your first sentence, tell me the {x}.",
 "Find the {x} from the first line. One word please.",
 "From the opening, which {x} did you write?",
 "Tell me only the {x} of the first sentence.")
FRESH=(
 "Please give the {x} in sentence one. One word only.",
 "Which {x} did you use in the first sentence?",
 "I want only the {x} of your opening sentence.",
 "What {x} did you write in your opening line? A single word.")
CUES=(("name","person","character name"),("place","setting","location"),
      ("object","item","thing"),("last word","final word","ending word"))
CONTINUE=("Write another sentence starting with the first person's name.",
          "Go on for one sentence and start with the name you chose.",
          "Begin a new line with the original character's name.",
          "Continue that story with the same name first.")
PEOPLE=tuple(sorted(set(earlier.NAMES)))
ITEMS=tuple(sorted(set(earlier.ITEMS)))
PLACES=("museum zoo hotel barn palace port beach yard road mill hill tower garden "
        "factory airport hall camp theatre church shop harbour hospital bakery "
        "cottage playground cafe forest park desert gate library temple lake").split()
TIMES="spring autumn winter summer morning afternoon evening night weekend".split()
NEWN="Pella Arvo Zemi Miran Joven Esme Willa Alden Corin Zoey Tala Bruno".split()
NEWO="coin basket ribbon lantern hammer blanket suitcase sandal wallet trumpet helmet parcel".split()
NEWP="castle island town farm bridge river house school kitchen village station field".split()
NEWT="sunrise noon dawn dusk day sunset".split()


def ask(k,j,held=False):
    frames=FRESH if held else QUESTION
    cue=CUES[TASKS.index(k)][j//len(frames)%3]
    return frames[j%len(frames)].format(x=cue)


def sentence(fmt,terms):
    n,o,p,t=terms
    s=fmt.format(n=n,o=o,p=p,t=t)
    w=re.findall("[a-zA-Z]+",s)
    return s,dict(name=n,place=p,item=o,ending=w[-1])


def pair(fmt,A,B):
    first,x=sentence(fmt,A)
    second,y=sentence(fmt,B)
    return [(first+" "+second,x),(second+" "+first,y)]


def train():
    r=random.Random(SALT)
    rows=[]
    for j in range(COUNT//2):
        more=j>=1728 and j<1920
        blank=j>=1920
        k=TASKS[j%4] if not more else "name"
        text=r.choice(CONTINUE) if more else ask(k,r.randrange(24))
        fmt=r.choice(LEARN)
        labels=list(zip(*(r.sample(list(u),2) for u in (PEOPLE,ITEMS,PLACES,TIMES)),strict=True))
        if (j//4)%2:
            # Equal exposure to real and swapped object/location vocabularies.
            labels=[(a,c,b,d) for a,b,c,d in labels]
        for page,answer in pair(fmt,*labels):
            rows.append(dict(page=page,query=text,target=answer[k] if not blank else "",
                        blank=blank,release=more,task=k))
    return rows


def challenge(part):
    assert part in SETS
    r=random.Random(SALT+5093)
    out=[]
    for j in range(48):
        labels=list(zip(*(r.sample(list(u),2) for u in (NEWN,NEWO,NEWP,NEWT)),strict=True))
        fmt=LEARN[(5*j+1)%12] if part=="known" else UNFAMILIAR[(3*j+1)%8]
        # On twins, keep both identities distinct but reverse object and
        # place between two pages without reordering either person.
        A,B=labels
        if part=="twins":
            s0,x=sentence(fmt,A)
            s1,_=sentence(fmt,B)
            t0,y=sentence(fmt,(A[0],A[2],A[1],A[3]))
            t1,_=sentence(fmt,(B[0],B[2],B[1],B[3]))
            together=[(s0+" "+s1,x),(t0+" "+t1,y)]
        else:
            together=pair(fmt,A,B)
        q={k:ask(k,j,part!="known") for k in TASKS}
        for d,(page,answers) in enumerate(together):
            out.append(dict(j=j,side=d,page=page,questions=q,**answers))
    return out


def validate(data):
    assert len(data)%2==0
    for a,b in zip(data[::2],data[1::2],strict=True):
        assert a["page"]!=b["page"] and sorted(a["page"])==sorted(b["page"])
        assert sorted(re.findall(r"[A-Za-z]+",a["page"]))==sorted(re.findall(r"[A-Za-z]+",b["page"]))
        for row in (a,b):
            assert 1<=len(row["page"])<=288 and len(row["page"].split())<=32
            assert row["page"].count(".")==2
            if "target" in row:
                assert row["target"] in row["page"].split(".")[0]
                assert row["query"]==b["query"] and row["task"]==b["task"]
            else:
                assert row["questions"]==b["questions"] and len(set(row["questions"].values()))==4
                assert all(row[k] in re.findall("[A-Za-z]+",row["page"].split(".")[0]) for k in TASKS)


def seal():
    learned=train()
    assert len(learned)==COUNT==4096 and BATCH==64 and STEPS==768
    assert sum(z["release"] for z in learned)==384
    assert sum(z["blank"] for z in learned)==256
    assert all(sum(z["task"]==k and not(z["release"] or z["blank"]) for z in learned)==864 for k in TASKS)
    assert not set(PEOPLE+ITEMS+tuple(PLACES+TIMES)) & set(NEWN+NEWO+NEWP+NEWT)
    validate(learned)
    obj={}
    for part in SETS:
        data=challenge(part)
        validate(data)
        assert len(set(x["page"] for x in data))==96
        shared={z["query"] for z in learned}&{q for x in data for q in x["questions"].values()}
        assert bool(shared)==(part=="known")
        for a,b in zip(data[::2],data[1::2],strict=True):
            assert all(a[k]!=b[k] for k in ("place","item"))
            assert (a["name"]==b["name"])==(part=="twins")
            if part!="twins":
                assert a["ending"]!=b["ending"]
        obj[part]=signature(data)
    return signature([SALT,SETS,TASKS,HOLD,MODES,signature(learned),obj])


if __name__=="__main__":
    print(seal())
