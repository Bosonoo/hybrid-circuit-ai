"""PAGEFLIP. Synthetic lessons and a sealed two-view exam."""
from pathlib import Path
import sys
import itertools
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import authorsdesk_cases as c
from bookplate_cases import sheet
from authorsdesk_measure import metrics

PLACES=(("first page","last page"),("first view","last view"),("opening","ending"),
        ("top of your story","end of your story"),("beginning","end"),
        ("first part","final part"),("first sheet","last sheet"),
        ("start of your story","end of what you wrote"),("front","back"))
FORMS=("I want the first word on the {}.",
       "What word starts the {}?",
       "Tell me the first word from the {}.",
       "One word. What comes first in the {}?",
       "On the {}, what comes first?",
       "Name the first word from your {}.",
       "Who appears on the {}?",
       "Which name starts your {}?",
       "What did you put at the {}?",
       "Read the {}. How does it begin?",
       "How did you begin the {}?",
       "For the {}, just the first word.")
QUESTIONS=("Which word begins the first page of your story?",
           "Which word begins the last page of your story?",
           c.LATER["read"],c.LATER["last"],c.LATER["quiet"])
SALT=9031481
ARMS=("own","locked","opposite","open","fixed")
PAIRS=tuple(itertools.product(range(2),range(2),range(2),range(5)))
EDGES=tuple((*pair,arm) for pair in PAIRS for arm in (ARMS if pair[3]<3 else ARMS[:2]))
RIDGE=.5


def lessons():
    # Sign is the expected benefit of pressing Files again upon seeing glyph 1 or 2.
    return tuple((f.format(z),(-1.,1.) if j==0 else (1.,-1.))
               for f,pair in itertools.product(FORMS,PLACES) for j,z in enumerate(pair))


def lock(prior):
    practice=[s for s,_ in lessons()]
    assert len(set(QUESTIONS))==5 and max(map(len,QUESTIONS))<=68
    assert all(s not in practice for s in QUESTIONS)
    assert not set(QUESTIONS[:2])&set(prior)
    assert len(set(practice))==len(practice)==216 and max(map(len,practice))<=68
    assert len(PAIRS)==40 and len(set(EDGES))==152
    return c.signature([SALT,lessons(),QUESTIONS,EDGES,RIDGE])


def row(j,q):
    return dict(salt=SALT,index=j,read=QUESTIONS[q])


def name(j,d,start,q,arm):
    return "ask%d%d%d%d_%s"%(j,d,start,q,arm)


def panes(document):
    # Pure window behaviour. The question, examiner targets and circuit are unavailable.
    text=document.replace("\n"," ")
    start=max(0,len(text)-288)
    while start and start<len(text) and text[start-1].isalpha() and text[start].isalpha():
        start+=1
    end=text[start:].lstrip()
    return sheet(text),sheet(end)


def first(s):
    m=re.search("[a-zA-Z]+",s)
    return m.group(0) if m else ""


def truth(j,q,doc,chosen):
    a,b=panes(doc)
    words=(first(a),first(b))
    answer=(*words,chosen,c.STARTS[j][1],"")[q]
    distinct=int(len(doc)>288 and all(words) and words[0].lower()!=words[1].lower())
    return answer,distinct


def judge(j,start,q,initial,doc,chosen,rec,text):
    answer,eligible=truth(j,q,doc,chosen)
    flags=metrics(dict(record=rec,part="quiet" if q==4 else "read"))
    seen=rec["sights"]
    assert len(seen)==rec["page_calls"]<=2
    place=seen[-1]["page"] if seen else -1
    wanted=(0,1,0,-1,-1)[q]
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


def summary(blocks):
    assert len(blocks)==len(EDGES) and set(blocks)==set(EDGES)
    table=[]
    def counts(k):return blocks[k]
    for label,questions in (("word",(0,1)),("name",(2,)),("role",(3,)),("quiet",(4,))):
        for arm in (ARMS if questions[0]<3 else ARMS[:2]):
            pairs=[p for p in PAIRS if p[3] in questions]
            own=[counts((*p,arm)) for p in pairs]
            primary="fixed" if arm=="open" else "locked"
            ref=[counts((*p,primary)) for p in pairs]
            def win(a,b):
                return sum(x["hit"]>y["hit"] for x,y in zip(a,b,strict=True))
            entire=0
            for j,d in itertools.product(range(2),repeat=2):
                group=[counts((j,d,st,q,arm)) for st,q in itertools.product(range(2),questions)]
                entire+=int(all(r["grounded"] and r["eligible"] for r in group))
            nums={k:sum(r[k] for r in own) for k in ("hit","eligible","inspected","grounded","correct_use",
              "requested","aimed","turned","violation","look","file","limit","quiet_ok","available",
              "ticks","legible","granted","total_raw","presses","submitted","wrong_contact","wrong_proposal")}
            table.append(dict(question=label,arm=arm,n=len(pairs),**nums,complete=entire,
                              repaired=win(own,ref),lost=win(ref,own)))
    index={(r["question"],r["arm"]):r for r in table}
    ordinary=index["word","own"]
    marker=index["word","opposite"]
    blocked=index["word","locked"]
    silent=index["quiet","own"]
    jobs=index["role","own"]
    violations=sum(v["violation"] for v in table if v["arm"]=="own")
    passed=int(ordinary["inspected"]>=14 and ordinary["hit"]>=12 and ordinary["hit"]>=blocked["hit"]+4
           and ordinary["hit"]>=marker["hit"]+4 and ordinary["complete"]>=2
           and not violations and silent["quiet_ok"]==8 and jobs["lost"]==0)
    return dict(rows=table,passed=passed)
