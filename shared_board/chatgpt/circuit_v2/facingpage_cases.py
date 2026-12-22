"""Which word followed a phrase in each of two manuscripts? Examiner only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import chaptermark_cases as survey
import foreleaf_cases as earlier
from chaptermark_cases import N,PANEL,PARENTS,signature,world
from midstream_cases import exact

SEED=4013749
QUOTE=("two","three")
OLD=("name","object","job")
ASK=(*QUOTE,*OLD)
DEV=PANEL[:2]
HELD=PANEL[2:]
FRAMES=("Which word did you put after '{}'? Just that word.",
        "In your story, what follows '{}'? A single word.")
MISSING=("splintered coracle","splintered iron coracle")
BASIC=("direct","sweep","scramble","opening","twist","release","opposite","blank")
GATE=("choice","confidence","wording","random")
ALL=(*BASIC,*GATE,"denied","redirect")
LIMIT=12
MINIMUM=8


def lock():
    assert earlier.N==N==12 and PANEL==("carry","fresh","return","single")
    return signature([survey.seal(),earlier.seal(),SEED,QUOTE,OLD,FRAMES,MISSING,BASIC,GATE,ALL,LIMIT,MINIMUM])


def extract(panel,docs):
    """Leave evaluation positions on this side of the measurement boundary."""
    assert len(docs)==2 and len(docs[0])==len(docs[1])==N
    out={k:[] for k in ASK}
    census=[]
    for j,item in enumerate(world.cases(panel)):
        books=[block[j] for block in docs]
        pairs=survey.select(panel,j,books)
        census.extend(z for z,_ in pairs)
        for index,k in enumerate(QUOTE):
            spec,w=pairs[index+1]
            prompt=FRAMES[int(panel in HELD)].format(w["cue"] if w else MISSING[index])
            assert len(prompt)<288 and prompt.isascii()
            if not w:
                out[k].append((prompt,("",""),(-1,-1),0,0))
                continue
            assert len(set(w["targets"]))==2
            assert spec["available"] and all(v not in w["cue"].split() for v in w["targets"])
            out[k].append((prompt,tuple(w["targets"]),tuple(a[1] for a in w["characters"]),1,spec["late_selected"]))
        for k in OLD:
            answers=tuple(world.named(panel,item,b) if k=="name" else item["item" if k=="object" else k] for b in books)
            out[k].append((earlier.prompts(panel)[k],answers,(-1,-1),1,0))
    return out,census


def mark(answer,target):
    hit=exact(answer,target)
    stopped=int(answer["reason"]=="end")
    emitted=answer["text"].strip()
    length=0
    for x,y in zip(emitted,target):
        if x!=y:
            break
        length+=1
    return dict(hit=hit,end=stopped,count=len(answer["ids"]),blocked=answer["blocked"],
            equal=int(bool(target) and emitted==target),prefix=length,
            difference=-1 if hit or not target else length,
            starts=int(bool(target) and emitted.startswith(target)),
            empty=int(not emitted),opaque=signature(answer))


def entry(panel,d,k,j,example,answers,signals,extras):
    question,labels,spots,eligible,later=example
    target,other=labels[d],labels[1-d]
    info=dict(panel=panel,draw=d,kind=k,j=j,eligible=eligible,late=later,ask=signature(question),
              target_length=len(target),offset=spots[d],rival_length=len(other),**signals)
    judged={}
    for name,reply in answers.items():
        x=mark(reply[j],target)
        x["peer"]=exact(reply[j],other) if target!=other else 0
        judged[name]=x
    for key,item in extras.items():
        item["position_hit"]=int(spots[d]>=0 and item["winner"]==spots[d])
    if eligible:
        assert (k in QUOTE)==(spots[d]>=0)
    return dict(row=info,scores=judged,contact=extras)


def joined(data):
    pool={}
    for z in data:
        t=z["row"]
        key=t["panel"],t["kind"],t["j"],t["draw"]
        assert key not in pool
        pool[key]=z
    assert len(pool)==2*2*N*len(ASK)
    links=[]
    for panel in HELD:
        for kind in ASK:
            for j in range(N):
                a,b=[pool[panel,kind,j,d] for d in (0,1)]
                u,v=a["row"],b["row"]
                assert u["ask"]==v["ask"] and u["eligible"]==v["eligible"] and u["late"]==v["late"]
                for mode in ALL:
                    pa,pb=a["scores"][mode],b["scores"][mode]
                    exact_pair=pa["hit"]*pb["hit"]
                    origin=int(a["scores"]["direct"]["hit"]*b["scores"]["direct"]["hit"])
                    switch=int(a["scores"]["redirect"]["peer"]*b["scores"]["redirect"]["peer"])
                    links.append(dict(panel=panel,j=j,kind=kind,mode=mode,valid=u["eligible"],late=u["late"],
                           pair=exact_pair,won=exact_pair*(1-origin),lost=origin*(1-exact_pair),
                           both_look=int(u["choice"] and v["choice"]),both_follow=exact_pair*switch))
    return links


def combine(trials):
    pairs=joined(trials)
    summary=[]
    for k in ASK:
        pool=[z for z in trials if z["row"]["kind"]==k and z["row"]["eligible"]]
        for mode in ALL:
            b=[z for z in pairs if z["kind"]==k and z["mode"]==mode and z["valid"]]
            assert len(b)*2==len(pool)
            dev=[z["scores"]["direct"]["hit"] for z in pool]
            seq=[z["scores"][mode] for z in pool]
            measures={v:sum(t[v] for t in seq) for v in ("hit","peer","end","blocked","equal","empty","starts")}
            counts={v:sum(t[v] for t in b) for v in ("pair","won","lost","both_follow")}
            use=("choice" if mode=="redirect" else mode) if mode in (*GATE,"redirect") else None
            look=[z["row"][use] if use else int(mode not in ("direct","denied")) for z in pool]
            summary.append(dict(kind=k,mode=mode,opportunities=24,eligible=len(b),n=len(pool),
                visits=sum(look),**counts,**measures,
                spent=sum(q*z["row"]["views_" + ("peer" if mode in ("opposite","redirect") else "self")]
                    if mode not in ("opening","blank") else q for q,z in zip(look,pool,strict=True)),
                repair=sum((1-t)*u["hit"] for t,u in zip(dev,seq,strict=True)),
                spoil=sum(t*(1-u["hit"]) for t,u in zip(dev,seq,strict=True)),
                later=sum(x["late"] for x in b),late_pair=sum(x["late"]*x["pair"] for x in b)))
    return summary,pairs


def decide(totals):
    table={(r["kind"],r["mode"]):r for r in totals}
    old=[table[k,"choice"]["spoil"] for k in OLD]
    rows=[]
    for k in QUOTE:
        def value(m):
            return table[k,m]["pair"]
        assert value("direct")==value("blank")==value("denied")
        opportunities=table[k,"choice"]["eligible"]
        n=value("choice")
        switched=table[k,"choice"]["both_follow"]
        passed=int(opportunities>=MINIMUM and n>=MINIMUM and 5*n>=3*opportunities and
            n>=value("direct")+6 and n>=max(value("opening"),value("scramble"))+4 and
            2*switched>=n and max(old)<=2)
        forced=int(opportunities>=MINIMUM and value("sweep")>=value("direct")+6 and 2*value("sweep")>=opportunities)
        rows.append(dict(kind=k,eligible=opportunities,chosen=n,causal=switched,forced=value("sweep"),
             direct=value("direct"),opening=value("opening"),scramble=value("scramble"),twist=value("twist"),
             name_loss=old[0],object_loss=old[1],job_loss=old[2],access=forced,passed=passed))
    return rows


def finish(trials):
    summary,pairs=combine(trials)
    return dict(totals=summary,decision=decide(summary),pair_digest=signature(pairs),trial_digest=signature(trials))
