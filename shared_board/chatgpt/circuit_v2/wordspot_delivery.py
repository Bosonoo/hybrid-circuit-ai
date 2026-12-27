"""WORDSPOT. Publish arithmetic, fingerprints and regressions, never the private working copy."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordspot_live as counts
import bookcloth_free as grade
import brocade_counts as g
from wordspot_read import (scripts,goal,VIEWS,LIMIT,tr,w,sha,pin,path,read,PURPOSE)
from brocade_verify import Lexicon
from brocade_report import answer
from report import output


from keystone_report import annotate
import promptbook_report as goals
from wordspot_read import prompts


def writer(home,i,a,lex):
    d=path(home,i,a)
    x,y=[read(d/(v+".json"))for v in ("exam","repeat")]
    p=x["proof"]
    assert x["stamp"]==y["stamp"]==pin(p)and p==y["proof"]
    assert (p["seed"],p["arm"],p["deck"],p["limit"])==(i,a,tr.PIN,LIMIT)
    assert p["purpose"]==pin(goal(i))==PURPOSE[i-1]and p["scripts"]==scripts()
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
    assert p["prompts"]==prompts.PIN
    checks=list(goals.annotate(p["events"],i,a,lex,LIMIT))
    return dict(seed=i,arm=a,**p["model"],exam=x["stamp"],repeat=sha(d/"repeat.json"),
        items=pin(visits),deck=p["deck"],purpose=p["purpose"],source=pin(scripts()),ticks=p["steps"],
        peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),first_ms=round(x["seconds"]*1.e3),
        repeat_ms=round(y["seconds"]*1.e3)),visits,dict(seed=i,arm=a,deck=p["prompts"],model=p["model"]["model"],items=pin(checks),
            exam=x["stamp"],events=pin(p["events"])),checks


def main(home):
    runs=[];items=[];answers=[];writers=[]
    for i in (1,2,3):
        if not (path(home,i,VIEWS[-1])/"repeat.json").exists():continue
        lex=Lexicon(home,i)
        for a in VIEWS:
            r,old,q,x=writer(home,i,a,lex)
            writers.append(r);answers.extend(old)
            runs.append(q);items.extend(x)
    assert writers
    panels=counts.total(writers,answers,runs,items)
    for k,t in dict(writers=writers,answers=answers,runs=runs,items=items,**panels).items():
        for j in range(0,len(t),648):output(f"wordspotlive_{k}_{j//648+1:03d}.csv",t[j:j+648])
    counts.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    main(Path(sys.argv[1]))
