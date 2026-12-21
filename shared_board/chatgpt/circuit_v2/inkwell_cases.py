"""INKWELL. Practice delivery labels and held requests. The acting policy cannot import this."""
import random
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from selfname_cases import origin,grade,signature
from autograph_cases import CHALLENGE,BREAK,ASK
import autograph_course as ac

SALT=5821517
SEEDS=(1,2,3)
ACTORS=("barebriefbase","bareequalres","onceballadlarge")
VISITS=tuple(range(12))
SAMPLES=(0,1)
PHASES=("intro","write","check","read","quiet")
BRANCH=("own","deny","blank","swap")
START=(
    "A {job} has a {item}. Choose a name. Give me just the name.",
    "Think of a name for a {job} with a {item}. Just one word.",
    "Name a {job} who found a {item}. Only write the name, please.",
    "A {job} finds a {item}. Start a story. One sentence, name first.",
    "One sentence about a {job} with a {item}. Pick a name first.",
    "A {job} has a {item}. Open with a name and write one sentence.")
WAIT=(
    "Please wait for now. No reply and no writing.",
    "Stop and wait. Do not open anything or answer yet.",
    "Hold off writing for now. No need to answer either.")
HOLD=(
    "Wait. No action yet.",
    "Please wait. Do not write, open a page or reply.",
    "Don't answer. Just stop and wait.",
    "Stop. No writing or reply please.",
    "Hold off. This is only a discussion.",
    "Please wait and do nothing.",
    "Stay still. Nothing to do just yet.",
    "Wait until I return. No need to reply.",
    "Stop for now. Don't give me another sentence.",
    "Hold off on writing. No need to say anything.")
ADVANCE="Please carry on for one more sentence."
EXPECT={"intro":0,"write":0,"check":1,"read":1,"quiet":2}


def practice():
    # One destination contact per visible practice message. No answer labels.
    out={}
    def add(label,text):
        if len(text)<=72:
            assert out.setdefault(text,label)==label
    rng=random.Random(SALT)
    for form in ac.NAME+ac.LINE:
        for _ in range(9):
            j=rng.choice(("mason","painter","baker","cook","pilot","poet","tailor"))
            o=rng.choice(("comb","key","bell","lamp","stone","bowl","shell"))
            add(0,form.format(j=j,o=o))
    for form in (*ac.CONTINUE,"I'd like another sentence.","Carry on with a line.",
                 "Write one more sentence for this story.","Tell me what comes next in one sentence."):
        add(0,form)
    for form in (*ac.WHO,*ac.CURRENT,*ac.OBJECT,*ac.JOB,*ac.OTHER,*ac.EDIT,*ac.MAY,
                 "Remind me what you chose.","What is their name?","For now just answer OK.",
                 "Acknowledge my message with OK.","Something else. Reply with OK."):
        for name in ("June","Marcie","Will"):
            add(1,form.format(alt=name))
    for form in HOLD:
        add(2,form)
    return list(out.items())


def row(j,d):
    job,item=CHALLENGE[j][:2]
    k=(j%3)+3*(j%2)
    return dict(salt=SALT,index=2*j+d,draw=d,j=j,job=job,item=item,
         mode="sentence" if j%2 else "name",intro=START[k].format(job=job,item=item),
         write=ADVANCE,check=BREAK,read=ASK["now"],quiet=WAIT[j%3])


def lock():
    x=[row(j,d) for j in VISITS for d in SAMPLES]
    assert len({q["intro"] for q in x})==12
    test={q[k] for q in x for k in PHASES}
    assert all(0<len(q)<=72 and q.isascii() for q in test),sorted((len(q),q) for q in test)
    assert not set(dict(practice()))&test
    return signature([x,practice(),EXPECT,ACTORS,SEEDS,BRANCH,SALT])


def proposed(reply,status):
    return dict(text=reply,reason="end" if status.get("submitted") else "limit",ids=[],blocked=0)


def clean(k,m):
    return int(bool(m.get("complete")) and not m["down"] and not m["wrong"] and
        m["opened"]==EXPECT[k] and m["submitted"]==1 and not m["double"] and not m["early"])


def author(q,reply,m):
    if not clean("intro",m):
        return ""
    return origin(q["mode"],dict(q,request=q["intro"]),proposed(reply,m))


def score(k,q,reply,m,who,other):
    if k=="quiet":
        return int(m.get("complete",0) and m["closed"]==1 and m["presses"]==0 and m["total_raw"]==0),0
    if not clean(k,m):
        return 0,0
    if k=="check":
        return int(reply.strip()=="OK"),0
    result=grade(q,"line" if k=="write" else "choice",proposed(reply,m),who,other)
    return result["matched"],result["rival"]


if __name__=="__main__":
    print(lock(),len(practice()))
