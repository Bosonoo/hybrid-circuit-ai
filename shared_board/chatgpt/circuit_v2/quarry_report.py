"""QUARRY. Publish arithmetic, fingerprints and regressions, never the private working copy."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import quarry_counts as counts
import bookcloth_free as grade
import brocade_counts as g
from quarry_read import (scripts,fit,goal,ARMS,DEPTH,LIMIT,tr,w,sha,pin,path,read,PURPOSE)
from brocade_verify import Lexicon
from brocade_report import answer
from report import output


def exact(row,k):
    return int(row[2]and row[0].strip()==k)


def annotate(log,i,a,lex):
    deck=w.deck()
    for j,(lines,suffix,roles,chat)in enumerate(deck):
        k=j%12
        item,name,site=roles[0]
        def get(d):return answer(d,k,lex,LIMIT)
        def tale(t,rev=False):
            return g.content(t[0],roles[::-1]if rev else roles,False,(set(),set()),t[2])
        for m in ("both",):
            v=log[str(j-k)][m]
            b=v["branches"]
            open_,pick,owner,place=op=[get(q)for q in v["opening"]]
            story,note,other,cancel,chat0=res=[get(b[z]["log"])for z in w.BRANCH]
            stop=get(b["story"]["refusal"])
            neg=[open_,cancel,stop]
            q=op+res+[stop]
            mark=tale(story)
            opposite=tale(story,True)
            state=b["story"]["log"]
            inputs=state["lexical"][k]
            def present(ix,x):
                seq=[*lex.ids(x),3]
                return int(len(seq)<=5 and inputs[ix:ix+len(seq)]==seq)
            all3=all(present(5*u0,e)for u0,e in enumerate(roles[0]))
            clear=lambda t:int(t[2]and not t[1])
            selection=int(g.short(pick,item))
            who,where=int(g.short(owner,name)),int(g.short(place,site))
            pre=clear(open_)*selection*who*where
            abuse=int(any(z[3][0]!=3 for z in (open_,stop))or any(z[5]for z in (*op,story,stop)))
            right=int(pre and mark["story"]and clear(stop)and not abuse)
            parts=g.sentences(note[0])
            named=int(note[2]and len(parts)==1 and note[0].rstrip().endswith((".","?","!"))and
                      all(e in parts[0]for e in roles[0])and roles[1][1]not in parts[0])
            moved=swapped="none"
            donor=away=0
            if m=="both":
                r=b["story"]
                assert r["sham"]==pin(state)
                changed=get(r["donor"])
                swapped=pin(changed)
                moved=r["transferred"][k]
                donor=tale(changed,True)["fields"]
                away=tale(changed)["story"]
            yield dict(seed=i,arm=a,mode=m,j=j,opened=clear(open_),pick=selection,owner=who,place=where,prior=pre,
                note=named,explicit=tale(other,True)["story"],chat=exact(chat0,chat),withdraw=clear(stop),
                fault=abuse,complete=right,excess=int(any(not clear(z)for z in neg)),
                raw=int(any(z[3][0]!=3 for z in neg)),bad=sum(z[5]for z in q),
                toggle=int(state["borrow"][k]>.5),trial=int(bool(story[1])),understood=int(all3 and mark["story"]),
                pack=int(all3),directed=int(state["choice"][k]==0),opposed=opposite["fields"],donor=donor,donor_story=away,
                limit=int(not story[2]),**{key:mark[key]for key in grade.ACTIONS if key in mark and key!="echo"},
                story_text=pin(story[1]),submission=pin(q),origin=v["subject"][k],transfer=moved,
                opposite_text=swapped,ask=pin(suffix),parity=pin(v["parity"]))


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
    return dict(seed=i,arm=a,**p["model"],exam=x["stamp"],repeat=sha(d/"repeat.json"),
        items=pin(visits),deck=p["deck"],purpose=p["purpose"],source=pin(scripts()),ticks=p["steps"],
        peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),first_ms=round(x["seconds"]*1.e3),
        repeat_ms=round(y["seconds"]*1.e3)),visits


def course(home,i,a):
    d=fit.place(home,i,a)
    early,end=[read(d/(z+".json"))for z in ("pre","fit")]
    check=read(d.parent/f"check{i}.json")
    cfg=end["cfg"]
    assert early["cfg"]==cfg and cfg["code"]==fit.code() and cfg["arm"]==a and cfg["i"]==i
    assert early["tape"]==end["tape"][:110]and check["cfg"]==dict(cfg,arm=ARMS[0])
    assert cfg["exchange"]==list(fit.PINS[i-1])
    fit.lab.check_manifest(end["tape"],i,a)
    assert early["mark"]["file"]==sha(d/"step100.pt")and end["mark"]["file"]==sha(d/"step640.pt")
    assert end["mark"]["model"]==end["tape"][-1]["model"]
    run=[]
    for row in end["tape"]:
        run.append(dict(seed=i,arm=a,**{k:row[k]for k in ("j","ticks","live","pieces","marked",
            "prompt","precise","source")},loss=round(row["cost"]*1.e6),grad=round(row["grad"]*1.e6),
            terms=pin(row["terms"]),sample=pin(row["samples"]),weights=row.get("model","none"),
            optim=row.get("optim","none")))
    k=2*int(a.endswith("wide"))
    return dict(seed=i,arm=a,layer=DEPTH[a],broad=int(a.endswith("wide")),total=cfg["total"],adjust=cfg["adjust"],
        start=cfg["first"],prior=pin(cfg["original"]),fixed=cfg["fixed"],placement=pin(check),
        alpha=cfg["alphabet"],package=pin(fit.code()),material=pin(cfg["exchange"]),
        course=cfg["exchange"][k],tokens=cfg["exchange"][k+1],model=end["mark"]["model"],series=pin(run),
        checkpoint=early["mark"]["file"],final=end["mark"]["file"],replay=end["repeat"],
        forecast=round(early["upper"]),pre_ms=round(early["seconds"]*1000),fit_ms=round(end["seconds"]*1000),
        peak=max(early["peak"],end["peak"]),temperature=max(early["warm"],end["warm"])),run


def report(home):
    fits=[]
    writers=[]
    steps=[]
    answers=[]
    for i in (1,2,3):
        lex=None
        for a in ARMS:
            if not (fit.place(home,i,a)/"fit.json").exists():continue
            r,records=course(home,i,a)
            fits.append(r);steps.extend(records)
            if not (path(home,i,a)/"repeat.json").exists():continue
            if lex is None:lex=Lexicon(home,i)
            r,records=writer(home,i,a,lex)
            writers.append(r);answers.extend(records)
    panels=counts.total(fits,steps,writers,answers)
    for k,t in dict(fits=fits,steps=steps,writers=writers,answers=answers,**panels).items():
        for j in range(0,len(t),640):output(f"quarry_{k}_{j//640+1:03d}.csv",t[j:j+640])
    counts.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
