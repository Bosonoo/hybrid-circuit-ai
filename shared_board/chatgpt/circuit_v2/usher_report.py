"""USHER. Replay checks and private-to-public conversion."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from usher_run import scripts,folder,goal,LIMIT,tr,sha,pin,read,revise,rows,approve,SETS,PANELS,base
from guestbook_report import grade,Lexicon,g,answer,annotate
from guestpass_cases import case
from report import output
import usher_counts as counts


def pressure(block,n,k):
    data={}
    previous=None
    for j,u in enumerate(block["calls"]):
        w=u["wait"]
        if previous is not None:assert w["prior"]==previous
        previous=w["state"]
        if not n<=j<=n+2:continue
        tag=counts.QUESTIONS[j-n]
        amplitude=w["level"][k]
        assert 0.<=amplitude<=1.
        raw=u["attempt"][k][0]
        chosen=u["tape"]["ids"][k][0]
        prior=w["before"][k]
        old=w["emitted"][k]
        assert old>=8 or old==3
        if not amplitude:assert raw==prior and old==chosen
        data.update({tag+"_"+field:value for field,value in dict(
                    level=round(amplitude*1.e6),unit=int(amplitude>=.5),stop=int(raw==3),
                    delivered=int(chosen==3),previous=int(prior==3),sent=int(old==3),
                    flip=int(prior!=raw),alter=int(chosen!=old)).items()})
    return data


def writer(home,i,lex):
    a="carry"
    d=folder(home,i)
    x,y=[read(d/(v+".json"))for v in ("exam","repeat")]
    p=x["proof"]
    assert x["stamp"]==y["stamp"]==pin(p)and p==y["proof"]
    assert (p["seed"],p["deck"],p["limit"])==(i,tr.PIN,LIMIT)
    assert p["purpose"]==pin(goal(i))and p["scripts"]==scripts()
    assert p["tasks"]==revise.DECK and p["parity"]==360
    original=read(base.folder(home,i,"settle")/"repeat.json")
    assert original["stamp"]==pin(original["proof"])==p["model"]["parent_exam"]
    items=list(grade(p,i,a,lex))
    for item in items:
        j=item["j"]
        k=j%12
        h=item["dataset"]+"_"+item["panel"]+"_"+str(j-k)
        current=p["episodes"][h]
        earlier=original["proof"]["episodes"][h]
        n=case(item["dataset"],item["panel"],j)["first"]
        for u,v in zip(current["calls"],earlier["calls"],strict=True):
            assert all(u[w]==v[w]for w in ("input","signals","bank","subject","trace_word","lexical","drive"))
        item.update(pressure(current,n,k))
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
    return dict(seed=i,arm=a,**p["model"],exam=x["stamp"],parity=p["parity"],repeat=sha(d/"repeat.json"),
        items=pin(visits),subjects=pin(items),deck2=p["tasks"],deck=p["deck"],purpose=p["purpose"],source=pin(scripts()),ticks=p["steps"],
        peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),first_ms=round(x["seconds"]*1.e3),
        repeat_ms=round(y["seconds"]*1.e3)),visits,items


def report(home):
    approve()
    writers=[]
    visits=[]
    items=[]
    for i in (1,2,3):
        if not (folder(home,i)/"repeat.json").exists():continue
        row,v,q=writer(home,i,Lexicon(home,i))
        writers.append(row)
        visits.extend(v)
        items.extend(q)
    tables=dict(writers=writers,visits=visits,items=items)
    tables.update(counts.total(**tables))
    for k,v in tables.items():
        for j in range(0,len(v),384):output(f"usher_{k}_{j//384+1:03d}.csv",v[j:j+384])
    counts.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
