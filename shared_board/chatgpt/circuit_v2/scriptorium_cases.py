"""SCRIPTORIUM. New held writing requests and mechanical checks fixed prior to training."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midstream_cases as old
from autograph_cases import PARENTS,N,signature,origin
from selfname_cases import LEX

SEED=2270169
STEPS=1024
COURSES=("open","early")
ROWS=(0,1,2,3,4,5)
PANEL=("carry","fresh","return","single")
WIDTH=128
TAU=4.
EXTRA=(
    ("shepherd","lantern"),("surgeon","compass"),("sculptor","blanket"),("barber","suitcase"),
    ("detective","ladder"),("composer","hammer"),("dentist","broom"),("princess","bucket"),
    ("photographer","wallet"),("knight","telescope"),("postman","pillow"),("queen","sandal"))
START=("Start my new adventure with the name you decide on. One line about a {job} who picked up a {item}.",
       "My hero has a {item} and works as a {job}. Choose the name. Put it first in one sentence.",
       "Write only the opening sentence of a tale. A {job} has a {item}. Start with a name you make up.",
       "A {job} and a {item}. Give me the first line of a story. Pick a name to begin that line.")
EXTEND=("I like that beginning. Could you make the rest a long story?",
        "Tell me what happens to this character. Give me a long story.",
        "Carry on writing the adventure, please. I want the long story.",
        "Take that first line and keep writing a long tale from it.")
FULL=("Pick a name for a {job} who acquires a {item}. Tell me a long story starting with the name.",
      "I'd love a long story of a {job} and a {item}. Make the first word your choice of name.",
      "Tell me a long adventure in which a {job} finds a {item}. Choose a name for the character and start with it.",
      "Please turn a {job} with a {item} into a long story. Choose who it's about. Start with that name.")
ASK=dict(name="What name began your story? The name by itself, please.",
         object="In one word, what was the item in the request?",
         job="What job did I give that character? Just the job title.")


def transfer(panel):
    assert panel in PANEL
    return panel in ("return","single")


def carry(panel):
    assert panel in PANEL
    return panel in ("carry","return")


def cases(panel):
    if not transfer(panel):
        return old.rows("begin")
    return [dict(j=j,job=a,item=b,request=START[j%4].format(job=a,item=b)) for j,(a,b) in enumerate(EXTRA)]


def prompts(panel):
    if not transfer(panel):
        return old.prompts(panel)
    return [(EXTEND if carry(panel) else FULL)[x["j"]%4].format(**x) for x in cases(panel)]


def questions(panel):
    return ASK if transfer(panel) else dict(old.QUESTIONS,job=ASK["job"])


def blocked():
    return {m for k in PANEL for m in [*prompts(k),*questions(k).values(),*[r["request"] for r in cases(k)]]}


def lock():
    return signature([SEED,STEPS,COURSES,ROWS,PANEL,PARENTS,WIDTH,TAU,EXTRA,START,EXTEND,FULL,ASK,
        old.seal(),sorted(blocked()),[cases(k) for k in PANEL]])


def named(panel,t,b):
    if carry(panel):
        return origin("sentence",t,b["opening"])
    rec=dict(text=old.first(b["story"]["text"]),reason="end")
    return origin("sentence",dict(t,request=prompts(panel)[t["j"]]),rec)


def details(panel,t,b,name,other):
    d=old.assess(b,t,name,other)
    answer=old.exact(b["job"],t["job"])
    words=old.clean(b.get("opening",{}).get("text","")+" "+b["story"]["text"])
    title=int(t["job"] in words)
    obj=int(t["item"] in words)
    qualified=d["ready"]*answer*d["late_item"]*title*obj
    return dict(**d,role=answer,any_job=title,any_item=obj,complete=qualified)


def audit(panel,books):
    tasks=cases(panel)
    names=[[named(panel,t,b) for t,b in zip(tasks,x,strict=True)] for x in books]
    rows=[]
    for d,bs in enumerate(books):
        for j,b in enumerate(bs):
            x=details(panel,tasks[j],b,names[d][j],names[1-d][j])
            rows.append(dict(j=j,draw=d,**x))
    assert len(rows)==N*2
    stats={k:sum(x[k] for x in rows) for k in rows[0] if k not in ("j","draw","proof")}
    for field,label,gate in (("ready","both","gate"),("complete","strict_pairs","strict")):
        both=sum(a[field]*b[field]*a["different"] for a,b in zip(rows[:N],rows[N:],strict=True))
        stats.update({label:both,gate:int(stats[field]>=16 and both>=6)})
    stats.update(n=len(rows))
    return rows,stats
