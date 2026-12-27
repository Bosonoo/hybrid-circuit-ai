"""HEIRLOOM. Verify recorded courses, state hashes and matched free replies."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import heirloom_counts as audit
from heirloom_read import (fit,sha,pin,read,scripts,folder,source,DECKS,ARMS,PURPOSE,LIMIT,first,second)
from frontporch_cases import STARTS,STYLES,ORDER
from playhouse_read import goal,w
from keystone_report import annotate
from brocade_verify import Lexicon
from brocade_report import answer
import brocade_counts as g
import frontporch_counts as review
from report import output


def course(home,i,a):
    d=fit.place(home,i,a)
    early,end=[read(d/(z+".json"))for z in ("pre","fit")]
    check=read(d.parent/f"check{a}{i}.json")
    cfg=end["cfg"]
    assert early["cfg"]==cfg and cfg["code"]==fit.code() and cfg["arm"]==a and cfg["i"]==i
    assert early["tape"]==end["tape"][:110]and check["cfg"]==cfg
    assert cfg["exchange"]==list(fit.lab.PINS[i-1])
    fit.lab.check_manifest(end["tape"],i,"linked")
    assert early["mark"]["file"]==sha(d/"step100.pt")and end["mark"]["file"]==sha(d/"step640.pt")
    assert end["mark"]["model"]==end["tape"][-1]["model"]
    run=[]
    for row in end["tape"]:
        run.append(dict(seed=i,arm=a,**{k:row[k]for k in ("j","ticks","live","pieces","marked",
            "prompt","precise","source")},loss=round(row["cost"]*1.e6),grad=round(row["grad"]*1.e6),
            terms=pin(row["terms"]),sample=pin(row["samples"]),weights=row.get("model","none"),
            optim=row.get("optim","none"),probe=int("different"in row),changed=row.get("different",0),
            routes=row.get("source_delta",0),diff=round(row.get("delta",0.)*1.e6),
            move=round(row["match"]*1.e9),gap=round(row["gap"]*1.e6),old=round(row["old"]*1.e6),
            **{k:row[k]for k in ("short","stops","early","past","right")}))
    k=2
    return dict(seed=i,arm=a,layer=12,first=ARMS.index(a),total=cfg["total"],adjust=cfg["adjust"],
        anchor=cfg["original"],joint=cfg["joint"],relay=cfg["relay"],teacher=cfg["teacher"],config=pin(cfg),start=cfg["first"],prior=pin(cfg["original"]),fixed=cfg["fixed"],placement=pin(check),
        alpha=cfg["alphabet"],package=pin(fit.code()),material=pin(cfg["exchange"]),
        course=cfg["exchange"][k],tokens=cfg["exchange"][k+1],model=end["mark"]["model"],series=pin(run),
        checkpoint=early["mark"]["file"],final=end["mark"]["file"],replay=end["repeat"],
        forecast=round(early["upper"]),pre_ms=round(early["seconds"]*1000),fit_ms=round(end["seconds"]*1000),
        peak=max(early["peak"],end["peak"]),temperature=max(early["warm"],end["warm"])),run


def report(home):
    table={k:[]for k in audit.INPUT}
    for i in STARTS:
        if not all((folder(home,i,a)/"repeat.json").is_file()for a in ARMS):continue
        lex=Lexicon(home,i)
        for a in ARMS:
            receipt,steps=course(home,i,a)
            auth,visits,attempts=writer(home,i,a,lex,receipt)
            table["fits"].append(receipt)
            table["steps"].extend(steps)
            table["runs"].append(auth)
            table["older"].extend(visits)
            table["items"].extend(attempts)
    table.update(audit.total(**table))
    for k,v in table.items():
        for j in range(0,len(v),384):output(f"heirloom_{k}_{j//384+1:03d}.csv",v[j:j+384])
    audit.check()


def writer(home,i,a,lex,receipt):
    d=folder(home,i,a)
    x,y=[read(d/(v+".json"))for v in ("exam","repeat")]
    p=x["proof"]
    assert p==y["proof"]and pin(p)==x["stamp"]==y["stamp"]
    assert p["scripts"]==scripts()and p["script"]==pin(scripts())
    assert p["prior"]==source(i)and (p["seed"],p["arm"],p["limit"])==(i,a,LIMIT)
    assert pin(p["learned"]["cfg"])==receipt["config"]and receipt["final"]==p["learned"]["last"]
    data=[]
    for name,study in zip(DECKS,(first,second),strict=True):
        for style in STYLES:
            for j in range(48):
                sample=study.cases.history(j,style)
                panel=sample["panel"]
                b=p["logs"][name][panel]
                replies=[b["opening"],*b["visits"][style]["replies"]]
                assert len(replies)==len(ORDER[panel])
                for t,reply in enumerate(replies):
                    data.append(dict(dataset=name,seed=i,arm=a,**review.mark(sample,j%12,reply,lex,LIMIT)(t)))
    assert p["purpose"]==PURPOSE[i-1]==pin(goal(i))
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
        original=p["records"][str(j-k)]["both"]
        t=original["branches"]
        steps=[*original["opening"],*[t[z]["log"]for z in w.BRANCH],t["story"]["refusal"]]
        allq=[answer(l,k,lex,LIMIT)for l in steps]+[*intro,s]
        bad=sum(1<<ix for ix,q in enumerate(allq)if q[5])
        quiet=[0,7,9,*range(len(steps),len(allq)-1)]
        assert len(steps)==10 and w.BRANCH[3] =="cancel"
        extra=sum(1<<ix for ix in quiet if not(allq[ix][2]and not allq[ix][1]and allq[ix][3][0]==3))
        visits[j].update(restricted=bad,utterance=extra)
    return dict(seed=i,arm=a,model=p["model"],start=receipt["anchor"],config=receipt["config"],
            repeats=p["prior"],exam=x["stamp"],again=sha(d/"repeat.json"),items=pin(data),prior=pin(visits),
            script=p["script"],program=pin(scripts()),ticks=p["ticks"],peak=max(x["peak"],y["peak"]),
            temp=max(x["warm"],y["warm"]),ms=round(x["seconds"]*1.e3),reverse=round(y["seconds"]*1.e3)),visits,data


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
