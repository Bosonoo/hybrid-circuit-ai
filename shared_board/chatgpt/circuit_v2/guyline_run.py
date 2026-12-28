"""GUYLINE. Include fresh natural instructions with no changes to the integrated contact."""
from pathlib import Path
from functools import lru_cache
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import guyline_fit as training
import widespanr_run as previous_run
from guyline_fit import place,guard,fit,torch,fingerprint,parts,read,save,sha,pin,ALL,ARMS,lessons
from widespanr_run import (original,test,TRIALS,VARIANTS,prior,aligned,contact,order,rows,reader,
                           deck,FIRST,episodes)
from widespan_cases import words,OBJECTS,ANCHORS,EVENTS,HELD,WINDOW
from wordfront_run import decode,yes
EXTRA={"result":"Operating the ~ produced this result. @.",
       "straight":"I tested the ~. Straight away @.",
       "work":"I had the ~ do its work. @.",
       "happened":"I tried the ~. Here is what happened. @."}
CHECKS=(*previous_run.CHECKS,*EXTRA)


@lru_cache(None)
def new(j,p):
    _,pair,flip,goal,position,_,roles,_,_=deck()[j]
    phrase=test.prompts(j)["body"]
    def expand(k,line):
        value=EVENTS[pair[k^flip]].result
        if ". @"in line:value=value.capitalize()
        return line.replace("~",OBJECTS[pair[k]]).replace("@",value)
    for k in (position,1-position):
        original_line=expand(k,HELD[1])
        assert phrase.count(original_line)==1
        phrase=phrase.replace(original_line,expand(k,EXTRA[p]))
    return phrase


@lru_cache(None)
def labels(j,p):
    v=words(new(j,p))
    tools=[n for n,w in enumerate(v)if w in OBJECTS][:2]
    marks=[n for n,w in enumerate(v)if w in ANCHORS][:2]
    assert len(tools)==len(marks)==2 and tools[0]<marks[0]<tools[1]<marks[1]
    choice,=[n for n,k in enumerate(tools)if v[k]==deck()[j][6][0][0]]
    focus,=[q for q in range(marks[-1]+1,len(v))if v[q]==v[marks[choice]]]
    assert all(0<r-k<=WINDOW for r,k in zip(marks,tools))
    return v,tools,marks,choice,focus


def audit():
    fresh=[]
    for p in EXTRA:
        for j in range(FIRST,96):
            labels(j,p)
            assert new(j,p)not in set(test.prompts(j).values())
            fresh.append(new(j,p))
    return pin(fresh)


def code():
    return dict(train=pin(training.code()),prior=pin(previous_run.code()),eval=sha(Path(__file__)),deck=audit())


def check_prior(h,i):
    d=previous_run.place(h,i)
    x,y=[read(d/(p+".json"))for p in ("exam","repeat")]
    r,=[k for k in rows("runs","widespanr")if k["seed"]==i and k["arm"]=="sharedwide"]
    assert pin(x["proof"])==x["stamp"]==y["stamp"]==r["exam"]and x["proof"]==y["proof"]
    assert sha(d/"repeat.json")==r["repeat"]and x["proof"]["cfg"]["code"]==previous_run.code()
    return x["stamp"],x["proof"]["arms"]


def measure(stack,j,panel,state):
    batch=deck()[j:j+12]
    s=stack[2]
    lines=[new(j+b,panel)for b in range(len(batch))]
    first,after,_=contact(stack,lines,state)
    mid=fingerprint(after)
    later,final,_=contact(stack,[z[7]for z in batch],after)
    assert mid==fingerprint(after)
    # Derive diagnostic labels only after all contacts are complete.
    goal=[x[6][0]for x in batch]
    other=[x[6][1]for x in batch]
    selected=decode(s,first[1][0])
    right=yes(s,selected,goal)
    wrong=yes(s,selected,other)
    end=yes(s,decode(s,later[1][0]),other)
    route,start,scores,sites,_,readout,hold,signal=first[-1]
    early=yes(s,decode(s,signal),goal)
    command=first[5][0].argmax(1)
    links=scores.softmax(2)
    focus=start.softmax(1)
    assert links.isfinite().all()and sites.isfinite().all()
    results=[]
    for b,x in enumerate(batch):
        def quantity(q):return round(float(q)*1.e6)
        v,tools,marks,t,f=labels(j+b,panel)
        w,r=tools[t],marks[t]
        hits=[int(scores[b,u].argmax()==k)for u,k in zip(marks,tools)]
        rival=scores[b,r].clone()
        rival[w]=-float("inf")
        results.append(dict(j=j+b,panel=panel,words=len(v),gap=r-w,prompt=pin(lines[b]),
             query=int(f>=0 and start[b].argmax()==f),available=int(f>=0),
             focus=quantity(focus[b,f])if f>=0 else -1,
             matched=hits[t],both=hits[0]*hits[1],first=hits[0],last=hits[1],
             weight=quantity(links[b,r,w]),gap_score=quantity(scores[b,r,w]-rival.max()),
             idle=int(links[b,r].argmax()==links.shape[-1]-1),target=quantity(sites[b,w]),
             peak=int(sites[b].argmax()==w),command=int(command[b]==0),choice=int(command[b]),
             read=int(readout[b,0]>0.),protect=int(hold[b,0]>0.),tool=int(right[b,0]),
             separate=int(early[b].all()),internal=int(right[b].all()),other=int(wrong[b].all()),
             later=int(end[b,2]),response=pin(selected[b].tolist())))
    return dict(before=fingerprint(state),request=fingerprint(first),mid=mid,
                later=fingerprint(later),last=fingerprint(final),items=results)


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")
    start=time.monotonic()
    reverse=phase=="repeat"
    d=place(h,i)
    path=d/(phase+".json")
    guard(h,start)
    orig,cfg=parts(h,out,i)
    previous,one=prior(h,i,original,"wordfront")
    other,two=prior(h,i,test,"widespan")
    prior_key,old_results=check_prior(h,i)
    proof=dict(baseline=prior_key,seed=i,source=cfg,previous=previous,other=other,code=code())
    loaded={}
    for arm in ARMS:
        model,cert=training.load(h,i,arm,orig[-1])
        assert cert["cfg"]["base"]==cfg
        loaded[arm]=(model,cert["mark"]["file"])
    loaded["initial"]=(orig[-1],cfg["reader"])
    proof["links"]={a:v[1]for a,v in loaded.items()}
    if path.exists():
        data=read(path)
        assert data["stamp"]==pin(data["proof"])and data["proof"]["cfg"]==proof
        if reverse:assert read(d/"exam.json")["proof"]==data["proof"]
        return
    results={}
    for arm in order(ALL,reverse):
        model=loaded[arm][0]
        s=fingerprint(model.state_dict())
        block=episodes((*orig[:3],model),reverse,lambda:guard(h,start))
        if arm=="initial":aligned(block,one,two)
        if arm in ("initial","plain"):
            expected=old_results["initial"if arm=="initial"else"sharedwide"]
            assert dict(model=s,**block)==expected
        current=(*orig[:3],model)
        for u in order(block["shared"],reverse):
            j=u["j"]
            _,state,_=contact(current,[z[5]for z in deck()[j:j+12]])
            assert fingerprint(state)==u["start"]
            for p in order(tuple(EXTRA),reverse):
                u["cases"][p]=measure(current,j,p,state)
                assert fingerprint(state)==u["start"]
        assert fingerprint(model.state_dict())==s
        results[arm]=dict(model=s,**block)
        print("GUYLINE",i,phase,arm,pin(block)[:12],round(time.monotonic()-start,2),flush=True)
    x=dict(cfg=proof,arms={a:results[a]for a in ALL})
    if reverse:assert read(d/"exam.json")["proof"]==x
    guard(h,start)
    save(path,dict(proof=x,stamp=pin(x),seconds=time.monotonic()-start))


if __name__=="__main__":
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    for value in sys.argv[4:]:run(h,out,int(value),sys.argv[3])
