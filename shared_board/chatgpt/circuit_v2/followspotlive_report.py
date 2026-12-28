"""Recount free prompt and retention checks in both processes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import followspotlive_counts as counts
import brocade_counts as g
from followspotlive_read import (scripts,goal,ARMS,LIMIT,tr,sha,pin,path,read,PURPOSE,prompts)
from brocade_verify import Lexicon
from brocade_report import answer
from report import output
from keystone_report import annotate
import promptbook_report as goals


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


def report(home):
    table={k:[]for k in counts.RAW}
    for i in (1,2,3):
        if not all((path(home,i,a)/"repeat.json").exists()for a in ARMS):continue
        lex=Lexicon(home,i)
        for a in ARMS:
            w,s,u,v=writer(home,i,a,lex)
            table["writers"].append(w)
            table["answers"].extend(s)
            table["runs"].append(u)
            table["items"].extend(v)
    table.update(counts.total(**table))
    for k,t in table.items():
        for j in range(0,len(t),640):output(f"followspotlive_{k}_{j//640+1:03d}.csv",t[j:j+640])
    counts.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
