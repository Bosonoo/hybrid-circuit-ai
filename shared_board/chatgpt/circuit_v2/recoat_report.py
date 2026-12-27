"""Export only submitted piece fingerprints, counts, diagnostic scores and run evidence."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import recoat_run as runner
from recoat_counts import WRITERS,PARTS,check,total
from brocade_report import answer
from keystone_report import annotate
from playhouse_read import goal,PURPOSE,LIMIT,w
import brocade_counts as g
import frontporch_counts as review
from recoat_cases import STARTS,PANELS,STYLES,ORDER,history,pin,Lexicon
from report import output


def extract(home,i,a,lex):
    d=runner.folder(home,i,a)
    f=d/"repeat.json"
    x,y=runner.read(d/"exam.json"),runner.read(f)
    v=x["proof"]
    assert v==y["proof"]and pin(v)==x["stamp"]==y["stamp"]
    assert v["scripts"]==runner.scripts()and v["limit"]==128 and v["deck"]==runner.PIN
    assert v["seed"]==i and v["arm"]==a
    tag=dict(seed=i,arm=a)
    items=[]
    for style in STYLES:
        for j in range(48):
            sample=history(j,style)
            panel=sample["panel"]
            p=v["logs"][panel]
            replies=[p["opening"],*p["visits"][style]["replies"]]
            assert len(replies)==len(ORDER[panel])
            for k,log in enumerate(replies):
                result=review.mark(sample,j%12,log,lex,v["limit"])(k)
                items.append(dict(**tag,**result))
    p=v
    assert p["purpose"]==PURPOSE[i-1]==pin(goal(i))
    assert p["model"]==runner.expected(home,i,a)
    runner.preceding(home,i,a,p["model"],p["records"],p["goals"])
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
    names=v["source"]
    assert pin(names)==v["parent"]
    info=dict(old=names["old"],new=names["new"],lesson=names["lesson"],anchor=names["anchor"])
    for k in PARTS:
        info[k]=v["groups"][k]
        info[k+"_n"]=names["counts"][k]
        info[k+"_0"]=names["before"][k]
        info[k+"_1"]=names["after"][k]
    return dict(**tag,**info,model=v["model"],n=52631190,deck=v["deck"],parent=v["parent"],exam=x["stamp"],
                repeat=runner.sha(f),answers=pin(items),control=pin(visits),scripts=pin(v["scripts"]),ticks=v["ticks"],
                peak=max(x["peak"],y["peak"]),warm=max(x["warm"],y["warm"]),
                init_ms=round(x['setup']*1000),start_ms=round(y['setup']*1000),first_ms=round(x["seconds"]*1000),again_ms=round(y["seconds"]*1000)),items,visits


def report(home):
    runs=[]
    trials=[]
    controls=[]
    for i in STARTS:
        if not all((runner.folder(home,i,a)/"repeat.json").is_file()for a in WRITERS):continue
        lex=Lexicon(home,i)
        for a in WRITERS:
            record,rows,visits=extract(home,i,a,lex)
            runs.append(record)
            trials.extend(rows)
            controls.extend(visits)
    assert runs
    export=dict(runs=runs,items=trials,older=controls,**total(runs,trials,controls))
    for k,series in export.items():
        for offset in range(0,len(series),320):
            output(f"recoat_{k}_{offset//320+1:03d}.csv",series[offset:offset+320])
    check()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
