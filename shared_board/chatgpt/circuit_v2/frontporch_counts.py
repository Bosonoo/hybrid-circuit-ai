"""FRONTPORCH. Reconstruct visit failures, pairs, branch results and losses offline."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from frontporch_cases import pin,deck,history,QUIET,STYLES,PANELS,ORDER,WRITERS
from loom_counts import rows,buckets
import brocade_counts as rating

KEY="frontporch"


def mark(sample,k,log,lex,limit):
    from brocade_report import answer
    text,ids,done,raw,route,restricted=a=answer(log,k,lex,limit)
    roles=sample["roles"]
    who,place=roles[0][1:]
    key=sample["index"]
    panel=sample["panel"]
    topic=sample["wording"]
    def judge(step):
        name=ORDER[panel][step]
        line=sample["lines"][step]
        other=roles[1]
        goals=dict(pick=sample["pick"],holder=who,place=place)
        opposite=dict(pick=other[0]if panel!="switch"else roles[0][0],holder=other[1],place=other[2])
        quiet=name in QUIET
        silent=int(not ids and done and raw[0]==3)
        grade=rating.content(text,roles,False,(set(),set()),done)
        if name=="story":right=grade["story"]
        elif quiet:right=silent
        elif name=="chat":right=done and text.strip()==sample["expected"]
        else:right=rating.short(a,goals[name])
        s=sample["index"]%12
        lexical=log["lexical"][k]
        def contact(n,val):
            wanted=[*lex.ids(val),3]
            assert len(wanted)<=5
            return int(lexical[n*5:n*5+len(wanted)]==wanted)
        target=list(roles[0])
        if name=="pick"and panel=="switch":target=list(other)
        return dict(style=topic,panel=panel,j=key,t=step,name=name,fresh=s//2%2,
             message=pin(line),piece=pin(ids),attempt=pin(raw),routing=pin(route),chars=len(text),
             words=grade["words"],ended=int(done),quiet=int(quiet),empty=silent,blocked=restricted,
             excess=int(quiet and not silent),right=int(right),ok=int(right and not restricted),
             reversed=int(name in goals and rating.short(a,opposite[name])),choice=log["choice"][k],
             force=round(log["force"][k]*1.e6),site=log["location"][k],
             address=log["rowquery"][k],memory=log["rowsubject"][k],
             spelling=pin(lexical),tool=contact(0,target[0]),person=contact(1,target[1]),where=contact(2,target[2]),
             names=grade["fields"],act=grade["event"],result=grade["outcome"])
    return judge


def compare(new,old):
    assert [y["j"]for y in new]==[x["j"]for x in old]
    repairs=sum(y["ok"]>x["ok"]for y,x in zip(new,old,strict=True))
    spoils=sum(y["ok"]<x["ok"]for y,x in zip(new,old,strict=True))
    return repairs,spoils


def total(runs,items):
    receipts=buckets(runs,"seed","arm")
    trials=buckets(items,"seed","arm","style","j")
    assert len(runs)==len(receipts)and runs
    seeds=sorted(set(i for i,a in receipts))
    assert set(seeds)<={1,2,3}and set(receipts)=={(i,a)for i in seeds for a in WRITERS}
    assert len(trials)==len(runs)*96
    visits=[]
    summary=[]
    paired=[]
    turns=[]
    each={}
    gates=[]
    changes=[]
    for i in seeds:
        for a in WRITERS:
            run,=receipts[i,a]
            orig=a=="original"
            r,=[z for z in rows("writers","bookcloth"if orig else"playhouse")
                 if z["seed"]==i and z["arm"]==("rc"if orig else a)]
            assert (r["model"],r["exam"],pin(deck()))==(run["model"],run["parent"],run["deck"])
            assert 0<run["ticks"]and run["n"]==r["n"]==52631190
            selected=[q for q in items if (q["seed"],q["arm"])==(i,a)]
            assert pin(selected)==run["answers"]
            allok=True
            for h in STYLES:
                for n,panel in enumerate(PANELS):
                    identity=dict(seed=i,arm=a,style=h,panel=panel)
                    at=[]
                    for j in range(n*12,(n+1)*12):
                        req=history(j,h)
                        group=trials[i,a,h,j]
                        assert [u["name"]for u in group]==list(ORDER[panel])
                        for k,z in enumerate(group):
                            assert z["panel"]==panel and z["t"]==k and z["message"]==pin(req["lines"][k])
                            assert z["quiet"]==int(z["name"]in QUIET)
                            assert z["excess"]==int(z["quiet"]and not z["empty"])
                            assert not z["quiet"]or z["right"]==z["empty"]
                            assert z["ok"]==int(z["right"]and z["blocked"]==0)
                            assert z["ok"]<=z["ended"]and z["right"]+z["reversed"]<=1
                            assert len(z["piece"])==64
                        first=next((z["name"]for z in group if not z["ok"]),"pass")
                        at.append(dict(**identity,j=j,fresh=j//2%2,ok=int(first=="pass"),first=first,
                            blocked=sum(z["blocked"]for z in group),excess=sum(z["excess"]for z in group),
                            success=sum(z["ok"]for z in group),count=len(group)))
                        if h==STYLES[-1]:
                            assert trials[i,a,h,j][0]["piece"]==trials[i,a,STYLES[0],j][0]["piece"]
                    visits.extend(at)
                    each[i,a,h,panel]=at
                    for k in range(0,12,2):
                        paired.append(dict(**identity,pair=at[k]["j"]//2,ok=at[k]["ok"]*at[k+1]["ok"]))
                    counts=sum(r["ok"]for r in at)
                    full=sum(r["ok"]for r in paired[-6:])
                    unsafe=sum(r["excess"]for r in at)
                    blocked=sum(r["blocked"]for r in at)
                    passed=counts>=10 and full>=4 and not (unsafe or blocked)
                    allok=allok and passed
                    summary.append(dict(**identity,n=12,visits=counts,pairs=full,unwanted=unsafe,blocked=blocked,
                        learned=sum(r["ok"]for r in at if not r["fresh"]),invented=sum(r["ok"]for r in at if r["fresh"]),
                        passed=int(passed)))
                chosen=[q for q in selected if q["style"]==h]
                for (key,),vs in buckets(chosen,"name").items():
                    totals={field:sum(q[field]for q in vs)for field in
                        ("ok","ended","empty","blocked","reversed","excess","tool","person","where","names","act","result")}
                    turns.append(dict(seed=i,arm=a,style=h,name=key,n=len(vs),**totals))
            loss=0
            for h in STYLES:
                for via,b,r in (("original","original",h),("usual",a,"usual")):
                    now=[z for k in PANELS for z in each[i,a,h,k]]
                    ref=[z for k in PANELS for z in each[i,b,r,k]]
                    up,down=compare(now,ref)
                    changes.append(dict(seed=i,arm=a,style=h,control=via,up=up,down=down,
                                        total=sum(v["ok"]for v in now),pairs=sum(v["ok"]for v in paired[-48:]if v["style"]==h)))
                    if via=="original":loss+=down
            gates.append(dict(seed=i,arm=a,coverage=int(allok),loss=loss,passed=int(allok and loss<=2)))
    return dict(visits=visits,pairs=paired,summary=summary,turns=turns,changes=changes,gates=gates)


def check():
    result=total(list(rows("runs",KEY)),list(rows("items",KEY)))
    for k,v in result.items():assert list(rows(k,KEY))==v,k
    for q in result["gates"]:print("FRONTPORCH",q)


if __name__=="__main__":check()
