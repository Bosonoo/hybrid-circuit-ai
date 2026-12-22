"""FLYDESK. New paired starts and independent layouts. Scoring stays off the desk."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inkwell_cases as old
from inkwell_cases import (VISITS,SAMPLES,SEEDS,ACTORS,CHALLENGE,ADVANCE,ASK,PHASES,
       BREAK,WAIT,EXPECT,signature,author,clean,score,practice)

SALT=9431771
BRANCH=(*old.BRANCH,"forced")
FRESH="Please go on for another sentence."
FIRST=(
 "A {j} has a {o}. Pick a name, please. Just one word.",
 "Name a {j} with a {o}. Write the name alone.",
 "One word please. Choose a name for a {j} with a {o}.",
 "Start a tale about a {j} with a {o}. One sentence, name first.",
 "A {j} finds a {o}. Open with one sentence. Give the name first.",
 "Write one line on a {j} with a {o}. Start with a name.")
RESTART=("start","aside")


def row(j,d):
    job=CHALLENGE[j][0]
    item=CHALLENGE[(j+7)%12][1]
    k=j%3+3*(j%2)
    return dict(salt=SALT,index=j,draw=d,j=j,job=job,item=item,
         mode="sentence" if j%2 else "name",intro=FIRST[k].format(j=job,o=item),
         write=FRESH if (j//2)%2 else ADVANCE,check=BREAK,read=ASK["now"],quiet=WAIT[j%3])


def lock():
    x=[row(j,d) for j in VISITS for d in SAMPLES]
    assert len({t["intro"] for t in x})==12
    assert len({(t["job"],t["item"]) for t in x})==12
    assert not {(t["job"],t["item"]) for t in x}&{c[:2] for c in CHALLENGE}
    assert len({t["index"] for t in x})==12
    test={q[k] for q in x for k in PHASES}
    assert all(0<len(q)<=72 and q.isascii() for q in test)
    assert not set(dict(practice()))&test
    assert sum(t["write"]==FRESH for t in x)==12
    return signature([x,practice(),EXPECT,ACTORS,SEEDS,BRANCH,SALT])


if __name__=="__main__":
    print(lock(),len(practice()))
