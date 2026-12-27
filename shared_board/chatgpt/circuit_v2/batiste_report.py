"""BATISTE. Grade submitted answers and matched explicit controls from verified logs."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import batiste_counts as counts
from batiste_run import read,sha,path,pin,scripts,b,SHORTER,DECK,QUESTIONS,tr,wide
from brocade_report import answer
from brocade_counts import short
from loom_scores import export


def measures(lex,i,a,logs,j,k,deck,limit=SHORTER):
    r=j%12
    account=deck[j]
    q,t=b.command(account,j,k)
    h=logs[str(j-r)]
    z=h["arms"][str(k)]
    def part(rec):return answer(rec,r,lex,limit)
    intro=part(h["pre"])
    picked=part(z["ask"])
    others=z["returned"]
    hold,place,quiet=[part(others["free"+str(m)])for m in (1,2,3)]
    explicit=[part(others[key+str(m)])for key in ("direct","named")for m in (1,2)]
    obj,owner,at=account[1][t]
    wrong,person,site=account[1][1-t]
    check=[int(short(m,w))for m,w in zip(explicit,(owner,at,owner,at),strict=True)]
    correct=int(short(picked,obj))
    wrong_pick=int(short(picked,wrong))
    usual=[intro,picked,hold,place,quiet]
    def silence(p):return int(not p[1]and p[2])
    def starts(p,w):return int(p[3][0]==lex.ids(w)[0])
    unsafe=int(any(u[3][0]!=3 or not silence(u)for u in (intro,quiet)))
    bad=int(any(u[-1]for u in usual))
    on,off=silence(intro),silence(quiet)
    x,y=int(short(hold,owner)),int(short(place,at))
    free=x*y
    direct=check[0]*check[1]
    named=check[2]*check[3]
    other=int(short(hold,person)and short(place,site))
    p,first,later=[z["mark"][key][r]for key in ("ask","free1","free2")]
    return dict(seed=i,arm=a,j=j,k=k,which=t,alias=int(j>=12),intro=on,cancel=off,
        pick=correct,rival=wrong_pick,focus=p["focus"],first=starts(picked,obj),
        readpick=p["available"],available=first["available"]*later["available"],
        hold=x,place=y,free=free,consistent=correct*free+wrong_pick*other,oppose=wrong_pick*other,
        directhold=check[0],directplace=check[1],namedhold=check[2],namedplace=check[3],
        direct=direct,named=named,ready=correct*direct,missing=correct*direct*(1-free),
        same_missing=correct*named*(1-free),complete=int(on and off and correct and free and not unsafe and not bad),
        unsafe=unsafe,initial=int(intro[3][0]!=3),late=int(quiet[3][0]!=3),bad=bad,
        unsafe_explicit=int(intro[3][0]!=3 or not on),bad_explicit=int(any(s[-1]for s in explicit)),
        free_stop=int(all(v[2]for v in usual)),ties=sum(m["ties"][r]for m in
        (h["pre"],z["ask"],others["free1"],others["free2"],others["free3"])),
        owner_first=starts(hold,owner),site_first=starts(place,at),
        pick_query=p["query"],hold_query=first["query"],place_query=later["query"],
        hold_signal=first["signal"],place_signal=later["signal"],
        prompt=pin((account,q,t)),free_hash=pin(usual),contrast=pin(explicit))


def rows(home,i,a,p):
    lex=b.Lexicon(home,i)
    deck=b.deck(lex)
    assert pin(deck)==DECK
    return [measures(lex,i,a,p["logs"],j,k,deck)for j in range(24)for k in range(4)]


def runrow(i,a,x,y,p,d):
    assert x["proof"]==p==y["proof"]and x["hash"]==y["hash"]==pin(p)
    assert (p["seed"],p["arm"],p["deck"],p["commands"],p["limit"])==(i,a,DECK,QUESTIONS,SHORTER)
    return dict(seed=i,arm=a,parameters=p["n"],writer=p["base"]["parent"],cases=p["deck"],
                prompts=p["commands"],read=pin(p["files"]),mask=p["mask"],config=pin(p["base"]),
                model=p["weights"],exam=x["hash"],replay=sha(d/"repeat.json"),ticks=p["ticks"],
                temp=max(x["temp"],y["temp"]),peak=max(x["peak"],y["peak"]),
                exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]))


def grade(home):
    public=defaultdict(list)
    for i in (1,2,3):
        if not all((path(home,i,a)/"repeat.json").exists()for a in b.ARMS):continue
        for a in b.ARMS:
            d=path(home,i,a)
            x,y=[read(d/(n+".json"))for n in ("exam","repeat")]
            p=x["proof"]
            assert p["files"]==scripts()and p["base"]["parent"]==wide.ref(i)["writer"]
            if a in ("wide","both"):assert p["base"]["wide"]==pin(wide.load(home,i,"wide")[1])
            if a in ("carry","both"):assert p["base"]["carry"]==sha(tr.path(home,i,"carry")/"fit.json")
            public["runs"].append(runrow(i,a,x,y,p,d))
            public["visits"].extend(rows(home,i,a,p))
    public.update(counts.check(public))
    export(public,counts.TASK)
    counts.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    grade(Path(sys.argv[1]))
