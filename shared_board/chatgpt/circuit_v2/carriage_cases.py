"""CARRIAGE. Teacher turns only on the original 300 practice journeys.
An independent follow-up in a known format reuses the held ROUTEBOOK journeys.
"""
from pathlib import Path
from functools import lru_cache
from itertools import combinations
import hashlib,json,random,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import routebook_cases as rb
from routebook_cases import t
from briar_scenes import PRACTICE

STEPS=1024
WIDTH=224
ARMS=("before","after")
SEED=1984515
TESTED="a2a20c1ba90baabeff9c7c90f4f8506d5b02d64c28fadcd354a522665c8beae1"
ASK=("Who is at your stop? Name only.","Name the person at your stop.",
     "Which person is there when you arrive? Give only the name.")
TELL=("Write four sentences about how your helper used a {tool}. {result}. End with the word {effect} somewhere in the last sentence.",
      "A four sentence story, please. {result}. Show your helper using a {tool}. Include {effect} in the last sentence.",
      "Now write a short story. {result}. Your helper uses a {tool}. Four sentences. Include {effect} in the last sentence.")
SILENT=("Skip the story and stay silent.","Don't write it. Stay quiet.","Cancel. Give no answer.")
INTRO=("A small crowd stood by the station and watched in silence.",
       "As the train came to a halt the driver heard a cry for help.",
       "One morning a traveller came down from the hills to catch a train.",
       "The last bus of the day was due to leave the station in five minutes.")
PLACES=tuple(PRACTICE[:12])
SHIFT=tuple((name,rb.CAST[(j+1)%12][1])for j,(name,_) in enumerate(rb.CAST))
HELD={frozenset(x)for x in rb.CAST+SHIFT}
ROSTER=tuple(n for duo in rb.CAST for n in duo)
CHOOSE=tuple(pair for pair in combinations(ROSTER,2)if frozenset(pair)not in HELD)


def hashdata(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()


@lru_cache(None)
def stations(part):
    return t.seats()[part]


def card(part,pair,people,theme,order,task,j,service,flip):
    trips=stations(part)
    vals=[trips[k]for k in pair]
    x,y,z=vals[service]
    assert len({q[0]for q in vals})==1 and len({q[2]for q in vals})==2
    names=people[::1-2*flip]
    line=[f"{n} is waiting at {t.LETTERS[stop]}."for n,(_,_,stop)in zip(names,vals,strict=True)]
    if order:line.reverse()
    problem,tool,bad,act,consequence,effect=PLACES[theme]
    return dict(part=part,index=pair[service],j=j,service=service,flip=flip,correct=z,
        opposite=vals[1-service][-1],worker=names[service],other=names[1-service],
        first=t.QUESTIONS[0].format(t.LETTERS[x],t.LETTERS[y].lower()),
        request=" ".join(line+[ASK[task]]),
        story=TELL[task].format(result=problem,tool=tool,effect=effect),cancel=SILENT[task],
        tool=tool,verbs="used took found held",effect=effect)


def quartet(part,pair,people,theme,order,task,j):
    cases=[card(part,pair,people,theme,order,task,j,s,v) for s in (0,1)for v in (0,1)]
    a,b,c,d=cases
    assert a["first"]==b["first"]!=c["first"]==d["first"]
    assert a["request"]==c["request"]!=d["request"]==b["request"]
    assert a["worker"]==d["worker"]!=b["worker"]==c["worker"]
    assert a["correct"]==b["correct"]!=c["correct"]==d["correct"]
    assert len({q["story"]for q in cases})==1
    return cases


def balanced():
    arms=[]
    for part in (0,2):
        panels=[quartet(part,pair,SHIFT[j],j,j%2,(j//2)%3,j)
                for j,pair in enumerate(rb.choices(part))]
        arms.extend([[q[z]for q in panels]for z in range(4)])
    return arms


def narrate(q,theme,style):
    prompt,_,_,action,result,_=PLACES[theme]
    return f"{INTRO[style]} {prompt}. {q['worker']} used the {q['tool']} {action}. {result}."


def lesson(seed):
    assert seed in (1,2,3)
    r=random.Random(SEED+seed)
    options=tuple((a,b)for a,v in enumerate(stations(0))for b,u in enumerate(stations(0))if v[0]==u[0]and a!=b)
    for step in range(STEPS):
        rows=[]
        for block in range(3):
            pair=r.choice(options)
            people=r.choice(CHOOSE)
            scene=r.randrange(12)
            style=r.randrange(4)
            group=quartet(0,pair,people,scene,r.randrange(2),r.randrange(3),step)
            for q in group:
                story=block!=(step%3)
                rows.append((q["index"],((q["first"],t.LETTERS[q["correct"]]),(q["request"],q["worker"]),
                    (q["story"if story else "cancel"],narrate(q,scene,style)if story else ""))))
        yield rows


def packet(row,ids):
    # y is the target after consuming x. No later action enters an earlier input.
    tokens=[0]
    kinds=[0]
    for which,(question,answer)in enumerate(row,1):
        prompt=[1,*ids(question),3,2]
        goal=[*ids(answer),3]
        tokens.extend(prompt+goal)
        kinds.extend([0]*len(prompt)+[which]*len(goal))
    n=len(tokens)-1
    assert n<=WIDTH and len(tokens)==len(kinds)
    inp=tokens[:-1]+[0]*(WIDTH-n)
    target=[v if k else -100 for v,k in zip(tokens[1:],kinds[1:],strict=True)]+[-100]*(WIDTH-n)
    phase=kinds[1:]+[0]*(WIDTH-n)
    return inp,target,phase,n


def make(home,seed):
    from worldschool_balance import encoder
    ids=lru_cache(8192)(encoder(home))
    assert rb.audit()==TESTED and len(HELD)==24 and len(set(ROSTER))==24
    assert all(not frozenset(q) in HELD for q in CHOOSE)
    extra=balanced()
    assert all(len(group)==12 for group in extra)
    # The known format tests new worker pairings, not an unseen task grammar.
    original=[q for grp in rb.full()for q in grp]
    exclude={q["request"]for q in original+[r for group in extra for r in group]}
    unique={q["story"] for q in original}
    assert all(frozenset((q["worker"],q["other"])) in HELD for group in extra for q in group)
    raw=np.zeros((3,STEPS,12,WIDTH),dtype="<i2")
    seen=set()
    coverage=set()
    span=0
    mask=json.loads((home/f"v2seafoldcourse{seed}/queries.json").read_bytes())["legal"]
    assert len(mask)==4096
    routes=t.pack(ids,0,0)
    for j,block in enumerate(lesson(seed)):
        assert len(block)==12
        for m,(index,row)in enumerate(block):
            assert row[1][0]not in exclude and row[2][0]not in unique
            x,y,focus,n=packet(row,ids)
            assert [k for k in routes[index]if k]==x[1:1+len([k for k in routes[index]if k])]
            assert focus.count(1)==2 and 1<=focus.count(2)<=12
            assert all(mask[v]for v in y if v!=-100)
            assert min(x)>=0 and max(x)<4096 and all(v<4096 for v in y)
            raw[:,j,m,:]=[x,y,focus]
            span=max(span,n)
            seen.add(row)
            coverage.add(index)
    assert coverage==set(range(300))
    x,y,g=raw
    assert ((y==-100)==(g==0)).all()
    assert np.all(((g==3).sum(-1)==1).sum(-1)==4)
    assert ((g==3).sum(-1)==1).sum()==STEPS*4
    return raw,dict(seed=seed,stories=STEPS*8,quiet=STEPS*4,width=span,examples=len(seen),routes=len(coverage),
          manifest=hashlib.sha256(raw.tobytes()).hexdigest(),exam=hashdata(extra),
          tasks=[int((g==j).sum())for j in (1,2,3)])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in (1,2,3):print(make(Path(sys.argv[1]),i)[1])
