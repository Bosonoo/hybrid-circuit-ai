"""CUEFRAME. Cross competing quote introductions and command combinations at fixed stories."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import helmsman_cases as s
from helmsman_cases import (STYLES,pin,trials,WORD,extra,learning,messages,play)
MODES=("direct",*s.ARMS)
CROSS=("practice","known","verbs","roles","held")


def cross(family,scenario):
    assert family in STYLES and scenario in CROSS[1:]
    blocks=[]
    for j,case in enumerate(play("direct")):
        f=s.HELD[family][(j//6)%2]if scenario in ("roles","held")else s.FORMS[family][j%8]
        q=s.UNSEEN[j%6]if scenario in ("verbs","held")else s.PAIRS[j%12]
        b=[s.twin(case["ask"],f,q,r)for r in (0,1)]
        if scenario=="held":assert trials()[j][STYLES.index(family)]==b
        blocks.append(b)
    return blocks


def group(i,t):
    q=extra(i,t)
    waves=[messages(q,t,True,v)for v in (0,1)]
    return waves,[[[x[0]for x in b[-2:]]for b in pair]for pair in q]


def record(j,family,contrast):
    outputs=[m for group in contrast for m in group]
    words=[WORD.findall(w.lower())for w in outputs]
    assert len(set(outputs))==len({pin(u)for u in words})==4
    assert len({pin(sorted(u))for u in words})==1
    return dict(j=j,family=family,messages=pin(outputs),stream=pin(words),bag=pin(sorted(words[0])))


def manifest(i):
    test={"practice":[record(t*8+j,STYLES[(8*t+j)%3],x)
          for t in range(128)for j,x in enumerate(group(i,t)[1])]}
    for name in CROSS[1:]:
        test[name]=[record(j,f,item)for f in STYLES for j,item in enumerate(cross(f,name))]
    return test


if __name__=="__main__":
    for i in (1,2,3):
        blocks=manifest(i)
        print("CUEFRAME",i,pin(blocks),*[len(set(q["stream"]for q in g))for g in blocks.values()])
