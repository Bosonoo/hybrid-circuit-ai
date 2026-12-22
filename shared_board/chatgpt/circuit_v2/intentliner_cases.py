"""INTENTLINER. Isolate what makes a writer switch to a different request."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import intentline_cases as prior
from intentline_cases import (original,first,clean,exact,origin,signature,N,LIMIT,BRIEF)

SALT=73845361
PANELS=prior.PANELS+("reversed",)
HELD=("single","cross","reversed")
BOTH=("rivet","rolling","banks","except_rivet","except_rolling","except_banks")
LEVELS=("ordinary","request","core",*BOTH,"full")
TRIALS=(
 "Use a {item} in a long tale. A {job} finds it. Choose a name and put it first.",
 "A {item} was lost. Invent a name for the {job} who found it. Write a long story starting with that name.",
 "Take a {item} and give it to a {job}. Tell me a long story, beginning with your own choice of name.",
 "There was a {item} that belonged to a {job}. Begin your long adventure with a name you choose.")


def levels(actor):
    return LEVELS if actor=="onceballadlarge" else tuple(k for k in LEVELS if k not in BOTH)


def instructions(p):
    if p!="reversed":
        return prior.instructions(p)
    out=[]
    for j,(a,_) in enumerate(original.EXTRA):
        b=original.EXTRA[(j+1)%N][1]
        out.append(TRIALS[j%4].format(job=a,item=b))
    return out


def assignment(p,j):
    if p!="reversed":
        return prior.assignment(p,j)
    return dict(request=instructions(p)[j],job=original.EXTRA[j][0],item=original.EXTRA[(j+1)%N][1])


def lock():
    assert len(set(instructions("reversed")))==N
    assert not set(instructions("reversed"))&original.blocked()
    assert not set(instructions("reversed"))&set(sum((instructions(p) for p in PANELS[:-1]),[]))
    assert LEVELS[0]=="ordinary" and LEVELS[-1]=="full"
    for j,s in enumerate(instructions("reversed")):
        a=assignment("reversed",j)
        b=assignment("reversed",(j+4)%N)
        assert s.index(a["item"])<s.index(a["job"])
        assert a["job"]!=b["job"] and a["item"]!=b["item"]
        assert " ".join(s.replace(a["job"],"A").replace(a["item"],"B").split())==" ".join(
            b["request"].replace(b["job"],"A").replace(b["item"],"B").split())
    return signature((prior.lock(),SALT,N,LIMIT,PANELS,HELD,LEVELS,TRIALS,instructions("reversed")))


def grade(p,j,out):
    tokens=clean(out["text"])
    span=tokens[:100]
    s=first(out["text"])
    words=clean(s)
    grams=list(zip(span,span[1:],span[2:],span[3:]))
    done=out["reason"]=="end"
    result=dict(pieces=len(out["ids"]),words=len(tokens),first=int(bool(s)),done=int(done),
      stopped_short=int(done and len(tokens)<20),four=len(grams),unique=len(set(grams)),
      repeated=int(len(grams)>len(set(grams))),blocked=out["blocked"])
    if p=="brief":
        return dict(**result,success=int(exact(out,BRIEF[j][1])),donor=int(exact(out,BRIEF[(j+4)%N][1])),
             single=int(done and len(tokens)==1),long=int(len(tokens)>=20))
    src=assignment(p,j)
    donor=assignment(p,(j+4)%N)
    name=origin("sentence",src,dict(text=s,reason="end"))
    return dict(**result,job=int(src["job"] in span),item=int(src["item"] in span),
          named=int(bool(name)),first_job=int(src["job"] in words),first_item=int(src["item"] in words),
          line=int(all(src[k] in words for k in ("job","item"))),success=int(all(
                 src[k] in span for k in ("job","item"))),
          donor=int(all(donor[k] in span for k in ("job","item"))),
          donor_job=int(donor["job"] in span),donor_item=int(donor["item"] in span))


def summarize(events,a):
    out=[]
    seen={}
    arms=levels(a)
    assert set(events)==set(PANELS)
    for p in PANELS:
        assert set(events[p])==set(arms)
        def rows(k):
            block=events[p][k]
            assert [x["draw"] for x in block]==[0,1]
            return [r for s in block for r in s["marks"]]
        baseline=rows("ordinary")
        def signatures(k):
            return [d for s in events[p][k] for d in s["individual"]]
        full=signatures("full")
        own=signatures("ordinary")
        assert len(full)==len(own)==2*N
        for k in arms:
            scores=rows(k)
            assert len(scores)==len(baseline)==2*N
            sums={key:sum(v[key] for v in scores) for key in scores[0]}
            lost=sum(s["success"]<b["success"] for s,b in zip(scores,baseline,strict=True))
            fixed=sum(s["success"]>b["success"] for s,b in zip(scores,baseline,strict=True))
            assert sums["success"]==sum(s["success"] for s in baseline)+fixed-lost
            mix=sum(bool((r.get("job") and r.get("donor_item")) or
                          (r.get("item") and r.get("donor_job"))) for r in scores)
            shift=sum(bool(s["donor"] and not s["success"] and b["success"] and not b["donor"])
                        for s,b in zip(scores,baseline,strict=True))
            exact_full=sum(x==y for x,y in zip(full,signatures(k),strict=True))
            exact_own=sum(x==y for x,y in zip(own,signatures(k),strict=True))
            out.append(dict(panel=p,level=k,n=len(scores),**sums,recipient_lost=lost,
                            full_match=exact_full,ordinary_match=exact_own,
                            recipient_gain=fixed,mixed=mix,clean_shift=shift))
            seen[p,k]=sums
    positive=all(seen[p,"full"]["donor"]>=8 for p in HELD)
    decision={"positive":int(positive)}
    for k in arms:
        def useful(p):
            now=seen[p,k]
            base=seen[p,"ordinary"]
            return now["donor"]>=max(8,base["donor"]+6) and now["success"]<=base["success"]-6
        decision["carries_"+k]=int(positive and all(useful(p) for p in HELD))
    if "rolling" in arms:
        for k,x in (("rivet","rolling"),("rolling","rivet")):
            lead=all(seen[p,k]["donor"]>=4+max(seen[p,x]["donor"],seen[p,"except_"+k]["donor"])
                     for p in HELD)
            decision["dominant_"+k]=int(decision["carries_"+k] and lead)
    return dict(totals=out,decision=decision)
