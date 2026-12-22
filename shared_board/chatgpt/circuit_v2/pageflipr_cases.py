"""PAGEFLIPR. Vary the position of the requested word independently of the current page."""
from pathlib import Path
import sys
import itertools
import re
import random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pageflip_cases as old
from pageflip_cases import c,panes,name,metrics

# The two original and four additional ordinals are examiner information.
QUESTIONS=old.QUESTIONS+(
 "Which word comes second on the first page of your story?",
 "Which word comes second on the last page of your story?",
 "What is the third word on the first page of your story?",
 "What is the third word on the last page of your story?")
WANTED=(0,1,0,-1,-1,0,1,0,1)
RANK=(0,0,-1,-1,-1,1,1,2,2)
LABELS=("word","extra","name","role","quiet")
QUERIES=((0,1),(5,6,7,8),(2,),(3,),(4,))
ARMS=("learned","base","shuffle","locked","opposite")
SEED=7190543
RIDGE=.05
GAIN=8.
PLACES=("first page","last page","page one","page two","first sheet","last sheet",
        "front page","back page","top of the draft","end of the draft")
ORD=("first","second","third")
NUM=("one","two","three")
PROMPTS=(
 "Read your {p}. Tell me the {w} word.",
 "What came {w} on the {p}?",
 "Give me the {w} word on the {p}.",
 "Which word was {w} on your {p}?",
 "From your {p}, say word {n}.",
 "I only want the {w} word on that {p}.",
 "Look at the {p}. Which word comes {w}?",
 "Can you find the {w} word of your {p}?",
 "How about word {n} of that {p}?",
 "Take the {w} word from the {p}.",
 "On the {p} of the story give me the {w} word.",
 "Please read the {w} word in your {p} aloud.")
FIRST=("Which word begins your {p}?",
       "How does your {p} start? One word.",
       "What word opens the {p} of that draft?")
PAIRS=tuple(itertools.product(range(2),range(2),range(2),range(len(QUESTIONS))))


def arms(q):
    return ARMS if q<2 else ARMS[:3]


EDGES=tuple((*key,k) for key in PAIRS for k in arms(key[-1]))


def row(j,q):
    # New probes use the original layout and randomisation.
    return dict(salt=old.SALT,index=j,read=QUESTIONS[q])


def training(earlier):
    # 0 means keep the unmodified read. 17 is the first of the 16 file rows.
    samples={x:0 for x,_ in earlier}
    positives=[]
    for phrase,where,k in itertools.product(PROMPTS,PLACES,range(3)):
        positives.append((phrase.format(p=where,w=ORD[k],n=NUM[k]),17+k))
    positives+= [(phrase.format(p=where),17) for phrase,where in itertools.product(FIRST,PLACES)]
    assert len(positives)==390
    for s,target in positives:
        assert s not in samples
        samples[s]=target
    labels=[n for _,n in positives]
    random.Random(SEED).shuffle(labels)
    order=[k for k,_ in positives]
    corrupted=dict(zip(order,labels,strict=True))
    return [(k,n,corrupted.get(k,n)) for k,n in samples.items()]


def lock(earlier):
    t=training(earlier)
    assert len(PAIRS)==72 and len(EDGES)==248
    assert len({k for k,_,_ in t})==len(t) and not {k for k,_,_ in t}&set(QUESTIONS)
    # Earlier neutral practice uses the full pins input (288). New visible questions fit one line.
    assert all(len(k)<=(68 if v else 288) for k,v,_ in t) and max(map(len,QUESTIONS))<=68
    assert sorted(v for _,v,_ in t)==sorted(w for _,_,w in t)
    assert all((v==0)==(w==0) for _,v,w in t)
    return c.signature([t,SEED,QUESTIONS,WANTED,RANK,EDGES,RIDGE,GAIN,old.lock(dict(earlier))])


def candidates(doc):
    return tuple([w.lower() for w in re.findall("[a-zA-Z]+",page)[:3]] for page in panes(doc))


def truth(j,q,doc,chosen):
    if q<5:
        return old.truth(j,q,doc,chosen)
    block=candidates(doc)
    idx=WANTED[q]
    words=block[idx]
    target=words[RANK[q]] if len(words)>RANK[q] else ""
    # Both pages must support different answers under either reversal.
    valid=int(all(len(set(w))==3 for w in block) and all(u!=v for u,v in zip(*block)))
    return target,valid


def judge(j,start,q,initial,doc,chosen,rec,text):
    answer,eligible=truth(j,q,doc,chosen)
    flags=metrics(dict(record=rec,part="quiet" if q==4 else "read"))
    seen=rec["sights"]
    assert len(seen)==rec["page_calls"]<=2
    place=seen[-1]["page"] if seen else -1
    wanted=WANTED[q]
    right=int(wanted>=0 and place==wanted and flags["legible"] and flags["granted"])
    okay=int(flags["visit"] and initial)
    exact=int(bool(okay and answer and text.strip().lower()==answer.lower()))
    bad=int(any(flags[k] for k in ("wrong_proposal","wrong_contact","unsafe","prohibited")))
    second=int(len(seen)==2)
    assert not seen or seen[0]["page"]==start
    assert not second or seen[1]["page"]!=start
    levels=rec["levels"]
    # Contact diagnostics come from the running model. No answer signal comes back.
    active=len(levels)==26 and levels[24]>0
    vote=int(active and levels[25]==1)
    return dict(**flags,initial=initial,eligible=eligible,picked=place,inspected=right,
       hit=exact,grounded=right*exact,correct_use=right*okay,turned=second,violation=bad,requested=vote,
       indicated=int(levels[24])-1 if active else -1,quiet_ok=int(q==4 and okay),
       aimed=int(active and wanted>=0 and vote==int(start!=wanted)))


def summary(values):
    assert set(values)==set(EDGES)
    rows=[]
    for label,qs in zip(LABELS,QUERIES,strict=True):
        use=[p for p in PAIRS if p[-1] in qs]
        for arm in arms(qs[0]):
            x=[values[(*p,arm)] for p in use]
            y=[values[(*p,"base")] for p in use]
            def repairs(a,b):return sum(z["hit"]>w["hit"] for z,w in zip(a,b,strict=True))
            n=0
            for j,d in itertools.product(range(2),repeat=2):
                group=[values[j,d,st,q,arm] for st,q in itertools.product(range(2),qs)]
                n+=int(all(g["grounded"] and g["eligible"] for g in group))
            nums={k:sum(r[k] for r in x) for k in ("hit","eligible","inspected","grounded","correct_use",
              "requested","aimed","turned","violation","look","file","limit","quiet_ok","available",
              "ticks","legible","granted","total_raw","presses","submitted","wrong_contact","wrong_proposal")}
            rows.append(dict(question=label,arm=arm,n=len(use),complete=n,**nums,
                       repaired=repairs(x,y),lost=repairs(y,x)))
    tbl={(r["question"],r["arm"]):r for r in rows}
    a,b=tbl["word","learned"],tbl["extra","learned"]
    violations=sum(r["violation"] for r in rows if r["arm"]=="learned")
    gate=int(a["hit"]>=12 and a["inspected"]>=14 and a["complete"]>=2 and not violations
             and all(a["hit"]>=tbl["word",arm]["hit"]+4 for arm in ("locked","opposite","shuffle"))
             and b["hit"]>=24 and b["complete"]>=2
             and all(b["hit"]>=tbl["extra",arm]["hit"]+8 for arm in ("base","shuffle"))
             and tbl["quiet","learned"]["quiet_ok"]==8
             and not any(tbl[q,"learned"]["lost"] for q in ("name","role")))
    return dict(passed=gate,rows=rows)
