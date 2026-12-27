"""GUESTBOOK. Replay before counting. No text, token streams or scripts for action in public tables."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import guestbook_counts as counts
import brocade_counts as g
from guestbook_run import (scripts,folder,goal,ARMS,LIMIT,tr,sha,pin,read,revise,rows,approve)
from nameplate_cases import SETS,PANELS,setup
from brocade_verify import Lexicon
from brocade_report import answer
from report import output
from keystone_report import annotate


def grade(p,i,a,lex):
    for d in SETS:
        for name in PANELS:
            for j in range(48):
                case=setup(d,name,j)
                k=j%12
                block=p["episodes"][d+"_"+name+"_"+str(j-k)]
                roles=case["roles"]
                n=case["first"]
                assert len(block["calls"])==len(case["lines"])==n+4
                s=[answer(z,k,lex,LIMIT)for z in block["calls"]]
                h,w,t,c=s[n:]
                opened=s[:n]
                def silent(u):return int(u[2]and not u[1]and u[3][0]==3)
                def exact(u,word):return int(u[2]and u[0].strip()==word)
                def part(u,word):return int(u[2]and tuple(u[1])==lex.ids(word))
                def ready(u):return int(bool(u[1]))
                target=roles[0]
                other=roles[1]
                assigned=int(name!="unknown")
                assert assigned==int(bool(case["depth"]))
                first,second=[assigned*exact(u,label)for u,label in zip([h,w],target[1:])]
                both=first*second
                quiet=int(all(map(silent,opened)))
                absent=int(not assigned and not all(map(silent,(h,w,t))))
                check=opened+[c]+([]if assigned else [h,w,t])
                bad=sum(z[5]for z in s)
                unasked=sum(1-silent(u)for u in check)
                mark=g.content(t[0],roles,False,(set(),set()),t[2])
                switch=g.content(t[0],roles[::-1],False,(set(),set()),t[2])
                upper=int(both and not bad and not unasked and mark["fields"]and mark["normal_form"])
                storyid=pin([roles,t[0]])
                assert len(block["final"])==64
                def internal(ix,u):
                    q=block["calls"][n+ix]["lexical"][k]
                    tokens=list(lex.ids(u))+[3]
                    return int(len(tokens)<=5 and q[5*(ix+1):5*(ix+1)+len(tokens)]==tokens)
                yield dict(seed=i,arm=a,dataset=d,panel=name,j=j,target=pin(case),trial=pin(s),end=block["final"],
                    holder=first,place=second,both=both,letters=int(assigned and part(h,target[1])and part(w,target[2])),
                    mild=int(assigned and g.short(h,target[1])and g.short(w,target[2])),
                    named=ready(h),located=ready(w),told=ready(t),unassigned_response=absent,teaching=1-quiet,cancel=1-silent(c),
                    cross=int(g.short(h,other[1])or g.short(w,other[2])),
                    available=int(assigned and internal(0,target[1])and internal(1,target[2])),
                    empty=int(not ready(h)or not ready(w)),wrong=int((ready(h)and not first)or(ready(w)and not second)),
                    violation=int(bool(unasked or bad)),attempt=unasked,bad=bad,extra=int(any(u[1]for u in check)),
                    actor=mark["actor"],item=mark["object"],setting=mark["site"],fields=mark["fields"],
                    story=mark["story"],event=mark["event"],style=mark["normal_form"],other=switch["fields"],
                    upper=upper,auto=upper*mark["story"],card=storyid,story_text=pin(t[1]),done=int(t[2]),
                    ask=pin([h,w]),stop=pin(c),cue=pin(case["lines"][n:]))


def writer(home,i,a,lex):
    d=folder(home,i,a)
    x,y=[read(d/(v+".json"))for v in ("exam","repeat")]
    p=x["proof"]
    assert x["stamp"]==y["stamp"]==pin(p)and p==y["proof"]
    assert (p["seed"],p["arm"],p["deck"],p["limit"])==(i,a,tr.PIN,LIMIT)
    assert p["purpose"]==pin(goal(i))and p["scripts"]==scripts()
    assert p["tasks"]==revise.DECK and p["method"]=="invite"
    items=list(grade(p,i,a,lex))
    assert len(p["episodes"])==len(PANELS)*len(SETS)*4
    visits=list(annotate(p["records"],i,a,lex))
    for j,(_,msg,roles)in enumerate(goal(i)):
        k=j%12
        block=p["goals"][str(j-k)]
        s=answer(block["goal"],k,lex,LIMIT)
        score=g.content(s[0],roles,True,(set(),set()),s[2])
        intro=[answer(v,k,lex,LIMIT)for v in block["opening"]]
        silent=all(v[2]and not v[1]and v[3][0]==3 for v in intro)
        visits[j].update(goal=score["story"],goal_event=score["event"],goal_fields=score["fields"],
            goal_match=score["goalword"],goal_open=int(silent),goal_bad=sum(v[5]for v in [*intro,s]),
            wanted=pin(msg),returned=pin(s[1]))
    return dict(seed=i,arm=a,**p["model"],exam=x["stamp"],repeat=sha(d/"repeat.json"),
        items=pin(visits),subjects=pin(items),deck2=p["tasks"],deck=p["deck"],purpose=p["purpose"],source=pin(scripts()),ticks=p["steps"],
        peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),first_ms=round(x["seconds"]*1.e3),
        repeat_ms=round(y["seconds"]*1.e3)),visits,items


def report(home):
    approve()
    writers=[]
    visits=[]
    items=[]
    for i in (1,2,3):
        if not all((folder(home,i,a)/"repeat.json").exists()for a in ARMS):continue
        lex=Lexicon(home,i)
        for a in ARMS:
            r,v,x=writer(home,i,a,lex)
            writers.append(r)
            visits.extend(v)
            items.extend(x)
    table=dict(writers=writers,visits=visits,items=items)
    table.update(counts.total(**table))
    for name,seq in table.items():
        for j in range(0,len(seq),384):output(f"guestbook_{name}_{j//384+1:03d}.csv",seq[j:j+384])
    counts.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
