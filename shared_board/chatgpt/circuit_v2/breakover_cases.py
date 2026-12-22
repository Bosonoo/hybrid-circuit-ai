"""BREAKOVER. Fresh names, remarks and deterministic prior-history controls."""
import hashlib
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import parenthesisr_cases as source
from parenthesisr_cases import Trial,course,body

ARMS=source.ARMS
MODES=("continuous","cut","binary","smooth","displaced","sham","hold","decay")
STEPS=(0,1,2,4,8,16)
SALT=3754229
PANELS=(*source.PANELS,"other")
TOPICS=source.PRIMARY
NAMES=tuple(x+y for x in ("Synn","Wem","Koz","Druf","Yax","Tyb","Ky","Praw")
          for y in ("eve","an","uda","lin","osh","une","am","ori","iet","erson","oy","in"))
OTHERS=tuple(x+y for x in ("Dorr","Lirt","Griz","Hom","Flur","Wab","Fiv","Tem")
          for y in ("ald","eve","onth","yr","ah","yne","el","oni","ath","ott","ie","ina"))
OPEN=("{} made a boat.","{} stood on the hill.","{} played the piano.","{} caught the train.")
SUBJECTS=("After work","During lunch","In the park","At a party",
           "On the beach","At dusk","On Sunday","This morning")
REMARKS=(("I met a singer named {}.","I saw a sailor called {}."),
  ("I looked for a red {}.","I found a blue {} in the grass."),
  ("I chose {} for a different book.","I have chosen {} in the other tale."))
PRODUCTS=("scarf","stamp","bottle","case","lantern","feather","pencil","sock")


@lru_cache(maxsize=5)
def held(panel):
    if panel!="other":
        return source.held(panel)
    g=np.random.default_rng(SALT)
    pick=lambda s:s[g.integers(len(s))]
    rows=[]
    for j in range(128):
        x,y,z=source.independent(NAMES,g,3)
        intro=pick(OPEN).format(x)
        query=[pick(col) for col in course.orig.TRAIN]
        query[2]=source.CLARIFY[j%2]
        sheet=pick(source.old.PAPER)
        for k,line in enumerate(pick(course.orig.STUDY)):
            rows.append(Trial((intro,line.format(y)),tuple(query),sheet.format(x),sheet.format(z),
                       (x,y if k else x,y,x,""),z))
    return rows


def later(panel,commit):
    if panel!="other":
        return source.late(panel,commit)
    out=[]
    for j,row in enumerate(held(panel)):
        options=[z for z in NAMES if z not in (*row.target,row.alternative)]
        z=options[(j//2)%len(options)]
        x,y,_,a,b=row.target
        out.append(replace(row,history=(*row.history,source.LATER[commit].format(z)),
                       target=(x,z if commit else y,z,a,b)))
    return out


def line(panel,j,n,topic):
    if panel!="other":
        return source.intervening(panel,j,n,topic)
    index=j//2
    prefix=SUBJECTS[(n+index)%8]
    person=OTHERS[(17*index+n)%len(OTHERS)]
    target=PRODUCTS[(index+n+(n-1)//8)%8] if topic=="object" else person
    return prefix+" "+REMARKS[TOPICS.index(topic)][((n-1)//4+index)%2].format(target)


def times(panel):
    if panel=="other":
        return STEPS[1:]
    return source.LAGS


def lock():
    sets=[set(NAMES),set(OTHERS)]
    prior=set(source.VOCAB+course.NAMES+source.old.NAMES+source.old.ASIDES+
                 course.orig.NAMES+course.orig.FRESH)
    assert len(sets[0]|sets[1])==192 and not prior&(sets[0]|sets[1])
    assert max(map(len,NAMES+OTHERS))<body.CODE
    f=hashlib.sha256(repr((source.lock(),SALT,MODES,STEPS)).encode())
    for panel in PANELS:
        rows=held(panel)
        assert len(rows)==256
        f.update(repr(rows).encode())
        if panel!="warm":
            for c in (0,1):
                next_rows=later(panel,c)
                assert all(a.target[2]!=b.target[2] and a.target[0]==b.target[0]
                 and ((a.target[1]!=b.target[1])==bool(c)) for a,b in zip(rows,next_rows,strict=True))
                f.update(repr(next_rows).encode())
        if panel!="other":
            continue
        for t in TOPICS:
            for j in range(0,len(rows),2):
                all_lines=[line(panel,j,n,t) for n in range(1,17)]
                assert len(set(all_lines))==16
                for n,z in enumerate(all_lines,1):
                    assert z==line(panel,j+1,n,t) and len(z.split())<=body.LIMIT
                    f.update(z.encode())
    return f.hexdigest()
