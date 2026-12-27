"""MIDWORD. Check original signatures, every direct turn and all earlier tests."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midword_counts as audit
from midword_run import (sha,pin,read,scripts,folder,source,DECKS,ARMS,PURPOSE,LIMIT,first,second,rows)
from frontporch_cases import STARTS,STYLES,ORDER
from playhouse_read import goal,w
from keystone_report import annotate
from brocade_verify import Lexicon
from brocade_report import answer
import brocade_counts as g
import frontporch_counts as review
from report import output


def onset(proof,i,home):
    direct=0
    same=0
    same_raw=0
    previous=0
    equal=0
    def compare(history,reference,k,prior=True,old=False):
        nonlocal direct,same,same_raw,previous,equal
        for x,y in zip(history,reference,strict=True):
            if not prior:break
            s,t=([v for v in r["tape"]["ids"][k]if v>=0]for r in (x,y))
            head=s[0]==t[0]
            raw=x["attempt"][k][0]==y["attempt"][k][0]
            if old:
                previous+=1
                equal+=int(head and raw)
            else:
                direct+=1
                same+=int(head)
                same_raw+=int(raw)
            prior=s==t
        return prior
    for name,study,a in zip(DECKS,(first,second),("linked","w111"),strict=True):
        dest=study.folder(home,i,a)
        base,=[t for t in rows("runs",name)if t["arm"]==a and t["seed"]==i]
        assert sha(dest/"repeat.json")==base["repeat"]and proof["method"]["start"]==base["model"]
        p=read(dest/"repeat.json")["proof"]
        assert pin(p)==base["exam"]
        for style in STYLES:
            for j in range(48):
                panel=study.cases.history(j,style)["panel"]
                def logs(r):
                    b=r[panel]
                    return [b["opening"],*b["visits"][style]["replies"]]
                compare(logs(proof["logs"][name]),logs(p["logs"]),j%12)
    assert name=="recoat"
    for j in range(48):
        k=j%12
        a,b=(z["records"][str(j-k)]["both"]for z in (proof,p))
        active=compare(a["opening"],b["opening"],k,True,True)
        for branch in w.BRANCH:
            u,v=a["branches"][branch],b["branches"][branch]
            stay=compare([u["log"]],[v["log"]],k,active,True)
            if branch=="story":
                compare([u["refusal"]],[v["refusal"]],k,stay,True)
        a,b=(z["goals"][str(j-k)]for z in (proof,p))
        compare([*a["opening"],a["goal"]],[*b["opening"],b["goal"]],k,True,True)
    return dict(onsets=direct,onset_ok=same,unmasked_ok=same_raw,starts=previous,old_ok=equal)


def report(home):
    table={k:[]for k in audit.INPUT}
    for i in STARTS:
        if not all((folder(home,i,a)/"repeat.json").is_file()for a in ARMS):continue
        lex=Lexicon(home,i)
        for a in ARMS:
            auth,visits,attempts=writer(home,i,a,lex)
            table["runs"].append(auth)
            table["older"].extend(visits)
            table["items"].extend(attempts)
    table.update(audit.total(**table))
    for k,v in table.items():
        for j in range(0,len(v),384):output(f"midword_{k}_{j//384+1:03d}.csv",v[j:j+384])
    audit.check()


def writer(home,i,a,lex):
    d=folder(home,i,a)
    x,y=[read(d/(v+".json"))for v in ("exam","repeat")]
    p=x["proof"]
    assert p==y["proof"]and pin(p)==x["stamp"]==y["stamp"]
    assert p["scripts"]==scripts()and p["script"]==pin(scripts())
    assert p["prior"]==source(i)and (p["seed"],p["arm"],p["limit"])==(i,a,LIMIT)
    assert p["method"]["start"]!=p["model"]and p["method"]["before"]!=p["method"]["after"]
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
    return dict(seed=i,arm=a,model=p["model"],**p["method"],**onset(p,i,home),
            repeats=p["prior"],exam=x["stamp"],again=sha(d/"repeat.json"),items=pin(data),prior=pin(visits),
            script=p["script"],program=pin(scripts()),ticks=p["ticks"],peak=max(x["peak"],y["peak"]),
            temp=max(x["warm"],y["warm"]),load_ms=x["setup_ms"],ms=round(x["seconds"]*1.e3),reverse=round(y["seconds"]*1.e3)),visits,data


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
