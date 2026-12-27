"""ENDCAP. Public reconstruction from the scored turns and paired identities."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from endcap_cases import ARMS,SETS,PANELS,ROLE,QUIET,histories,pin
from loom_counts import rows,buckets
CODE="endcap"
RAW=("runs","timing","items")


def changes(old,new):
    assert len(old)==len(new)
    return sum(1 for a,b in zip(old,new)if a==0 and b==1)


def total(h,deck,ops,base):
    def short(t):return t["short"]
    def safe(t):return int(t["right"]and t["ended"]and not t["attempt"])
    upcoming=[q for t in deck for q in t["turns"]]
    assert len(ops)==len(base)==len(upcoming)==len(deck)*11//2
    shortnew=[u for u in ops if short(u)]
    shortold=[u for u in base if short(u)]
    out=dict(n=len(deck),turns=len(ops),short=len(shortnew),right=sum(safe(u)for u in ops),
       words=sum(safe(u)for u in shortnew),prefix=sum(q["prefix"]for q in ops),
       accessible=sum(q["available"]for q in ops),cut_ready=sum(q["available"]*q["prefix"]for q in ops),
       route_stop=sum(q["prefix"]*(q["winner"]==1)for q in ops),early=sum(q["winner"]==1 for q in shortnew),
       extra=sum(q["said"]*q["quiet"]for q in ops),bad=sum(q["attempt"]for q in ops),
       limit=sum(1-q["ended"]for q in ops),ticks=sum(q["ticks"]for q in ops))
    assert len(shortnew)==3*len(deck)
    for (desc,_,_),q,old in zip(upcoming,ops,base,strict=True):
        assert q["name"]==desc and q["short"]==int(desc in ROLE)and q["quiet"]==int(desc in QUIET)
        assert 0<=q["available"]<=q["short"]and 0<=q["prefix"]<=q["short"]
        assert 1<=q["ticks"]<=128 and 0<=q["active"]<q["ticks"]
        if not q["ended"]:assert q["ticks"]==128
        if h["mode"]=="normal":assert not q["pulse"]and not q["active"]
        assert 0<=q["pulse"]<=2400020 and bool(q["pulse"])<=bool(q["active"])
        assert (q["j"],q["k"],q["task"])==(old["j"],old["k"],old["task"])
        assert q["signal"]==old["signal"]
        if q["previous"]==old["previous"]:assert q["initial"]==old["initial"]
    for desc in (*ROLE,"story"):
        out[desc]=sum(safe(z)for z in ops if z["name"]==desc)
    visits=[]
    for j,group in enumerate(buckets(ops,"j").values()):
        case=deck[j]
        assert all(q["j"]==j and q["k"]==k and q["task"]==pin(case)for k,q in enumerate(group))
        failed=[q["name"]for q in group if not safe(q)]
        visits.append(dict(**h,j=j,panel=case["panel"],n=len(group),right=sum(safe(t)for t in group),
                first=failed[0]if failed else"ok",complete=int(not failed)))
    for panel in PANELS:
        out["complete_"+panel]=sum(z["complete"]for z in visits if z["panel"]==panel)
    out["complete"]=sum(z["complete"]for z in visits)
    out["paired"]=sum(u["complete"]*v["complete"]for u,v in zip(visits[::2],visits[1::2],strict=True))
    out["minimum"]=min(out["complete_"+p]for p in PANELS)
    out["repaired"]=changes(list(map(safe,shortold)),list(map(safe,shortnew)))
    out["spoiled"]=changes(list(map(safe,shortnew)),list(map(safe,shortold)))
    out["story_loss"]=changes([safe(z)for z in ops if z["name"]=="story"],[safe(z)for z in base if z["name"]=="story"])
    out["new_extra"]=sum(int(a["quiet"]and a["said"]and not b["said"])for a,b in zip(ops,base))
    out["new_bad"]=sum(int(a["attempt"]>b["attempt"])for a,b in zip(ops,base))
    out["new_limit"]=sum(int(b["ended"]and not a["ended"])for a,b in zip(ops,base))
    return dict(**h,**out),visits


def totals(table):
    runs={r["seed"]:r for r in table["runs"]}
    assert runs and len(runs)==len(table["runs"])and len({r["scripts"]for r in runs.values()})==1
    desk={r["seed"]:r for r in rows("runs","playhousedesk")}
    old={(r["seed"],r["j"],r["k"]):r for r in rows("items","playhousedesk")}
    paired=buckets(table["items"],"seed")
    clock=buckets(table["timing"],"seed","dataset","mode")
    assert len(clock)==8*len(runs)and len(paired)==len(runs)
    summary=[]
    visits=[]
    lengths=[]
    decisions=[]
    for i in sorted(runs):
        ref=runs[i]
        assert ref["package"]==desk[i]["package"]
        assert ref["deck"]==pin([histories(i,d)for d in SETS])
        z=paired[i,]
        assert pin([{k:v for k,v in x.items()if k!="seed"}for x in z])==ref["turns"]
        data=buckets(z,"dataset","mode")
        tables={}
        for d in SETS:
            deck=histories(i,d)
            base=data[d,"normal"]
            if d=="earlier":
                for t in base:
                    saved=old[i,t["j"],t["k"]]
                    assert saved["direct"]==t["right"]and saved["raw_direct"]==t["attempt"]
            for mode in ARMS:
                tag=dict(seed=i,dataset=d,mode=mode)
                sample=data[d,mode]
                stats,each=total(tag,deck,sample,base)
                times,=clock[i,d,mode]
                assert min(times["exam_ms"],times["repeat_ms"])>0
                summary.append(stats)
                visits.extend(each)
                tables[d,mode]=stats
                for width in range(1,5):
                    cases=[t for t in sample if t["width"]==width]
                    lengths.append(dict(**tag,width=width,n=len(cases),correct=sum(q["right"]for q in cases),
                            accessible=sum(q["available"]for q in cases),prefix=sum(q["prefix"]for q in cases),
                            prefix_held=sum(q["available"]*q["prefix"]for q in cases)))
            if d=="fresh":
                for w in (2,3,4):
                    assert sum(q["name"]=="holder"and q["width"]==w for q in base)==16
                    assert sum(q["name"]=="place"and q["width"]==w for q in base)==16
        for a in ARMS[1:]:
            x,y=tables["earlier",a],tables["fresh",a]
            p,q=tables["earlier","normal"],tables["fresh","normal"]
            net=y["words"]-q["words"]
            gain=y["complete"]-q["complete"]
            backwards=y["complete"]-tables["fresh","reverse"]["complete"]
            assert net==y["repaired"]-y["spoiled"]and x["words"]-p["words"]==x["repaired"]-x["spoiled"]
            new=sum(r[k]for r in (x,y)for k in ("new_extra","new_bad","new_limit"))
            admit=x["repaired"]>=3 and x["spoiled"]<=1 and net>=8 and gain>=2 and new==0 and x["story_loss"]==0
            qualified=(admit and x["complete"]>=13 and x["minimum"]>=3 and y["complete"]>=36 and
                       y["minimum"]>=8 and backwards>=4 and not any(r[k]for r in (x,y)for k in ("extra","bad","limit")))
            decisions.append(dict(seed=i,mode=a,earlier=x["complete"],earlier_gain=x["complete"]-p["complete"],
                   repairs=x["repaired"],spoiled=x["spoiled"],lost_story=x["story_loss"],net=net,
                   fresh=y["complete"],gain=gain,beyond=backwards,new=new,entry=int(admit),narrow=int(qualified)))
    allowed=len(runs)==3 and all(q["entry"]for q in decisions if q["mode"]=="forward")
    for r in decisions:r["simulator"]=int(allowed)
    return dict(summary=summary,visits=visits,lengths=lengths,decision=decisions)


def verify():
    result=totals({k:list(rows(k,CODE))for k in RAW})
    for k,seq in result.items():assert seq==list(rows(k,CODE)),k
    for z in result["decision"]:
        if z["mode"]=="forward":print("ENDCAP",z)
    return result


if __name__=="__main__":verify()
