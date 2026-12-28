"""Recount free prompt and retention checks in both processes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import intarsia_counts as counts
import brocade_counts as g
from intarsia_read import (scripts,goal,ARMS,fit,DEPTH,LIMIT,tr,sha,pin,path,read,PURPOSE,prompts)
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


def course(home,i,a):
    d=fit.place(home,i,a)
    early,end=[read(d/(z+".json"))for z in ("pre","fit")]
    check=read(d.parent/f"check{i}.json")
    cfg=end["cfg"]
    assert early["cfg"]==cfg and cfg["code"]==fit.code() and cfg["arm"]==a and cfg["i"]==i
    assert early["tape"]==end["tape"][:110]and check["cfg"]==dict(cfg,arm="select")
    assert cfg["exchange"]==list(fit.PINS[i-1])
    fit.check_manifest(end["tape"],i,a)
    assert early["mark"]["file"]==sha(d/"step100.pt")and end["mark"]["file"]==sha(d/"step640.pt")
    assert end["mark"]["model"]==end["tape"][-1]["model"]
    run=[]
    for row in end["tape"]:
        run.append(dict(seed=i,arm=a,**{k:row[k]for k in ("j","ticks","live","pieces","marked",
            "prompt","precise","source","original","emphasis","contrast","choices","indexes","wired","orient","bias")},loss=round(row["cost"]*1.e6),grad=round(row["grad"]*1.e6),
            return_grad=round(row["return_grad"]*1.e9),return_norm=round(row["return_norm"]*1.e9),
            terms=pin(row["terms"]),sample=pin(row["samples"]),weights=row.get("model","none"),
            optim=row.get("optim","none"),probe=int("different"in row),changed=row.get("different",0),
            routes=row.get("source_delta",0),diff=round(row.get("delta",0.)*1.e6)))
    k=0
    return dict(seed=i,arm=a,layer=DEPTH[a],first=0,total=cfg["total"],adjust=cfg["adjust"],selector=cfg["selector"]["filter"],old=cfg["reference"],legacy=cfg["legacy"],
        anchor=cfg["original"],start=cfg["first"],prior=pin(cfg["original"]),fixed=cfg["fixed"],placement=pin(check),
        alpha=cfg["alphabet"],package=pin(fit.code()),material=pin(cfg["exchange"]),
        course=cfg["exchange"][k],tokens=cfg["exchange"][k+1],model=end["mark"]["model"],series=pin(run),
        checkpoint=early["mark"]["file"],final=end["mark"]["file"],replay=end["repeat"],
        forecast=round(early["upper"]),pre_ms=round(early["seconds"]*1000),fit_ms=round(end["seconds"]*1000),
        peak=max(early["peak"],end["peak"]),temperature=max(early["warm"],end["warm"])),run


def report(home):
    table={k:[]for k in counts.RAW}
    for i in (1,2,3):
        if not all((path(home,i,a)/"repeat.json").exists()for a in ARMS):continue
        course0,tape=course(home,i,"select")
        table["fits"].append(course0)
        table["steps"].extend(tape)
        lex=Lexicon(home,i)
        for a in ARMS:
            w,s,u,v=writer(home,i,a,lex)
            table["writers"].append(w)
            table["answers"].extend(s)
            table["runs"].append(u)
            table["items"].extend(v)
    table.update(counts.total(**table))
    for k,t in table.items():
        for j in range(0,len(t),640):output(f"intarsia_{k}_{j//640+1:03d}.csv",t[j:j+640])
    counts.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
