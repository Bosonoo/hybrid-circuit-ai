"""FOREGO. Verify opposed requests, restricted attempts and first-decision exchanges."""
from pathlib import Path
from collections import defaultdict
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from forego_cases import ARMS,BRIEF,N,PANELS,STAGES,deck,pin
from loom_counts import rows,buckets
import brocade_counts as base

PINS=("4c0a440003a1b938fd857abd8b8009d167b97fc92445eb628e315205338875dc",
      "398211d804bbc488b44d54caa035d602dcff547c821c7d43179da38f7c3c38a5",
      "6c32cb71625797b678a3e101197d17f5ede682a637ba9e9c51ee146b919b76d5")
FIELDS=("ready","aside","right","mute","early","utter","attempt","extra","blocked","response","pair","complete","limited")
NAMES=("writer","word","route")


def flags(opening,mid,goal,answer,hold,stage):
    def still(a):
        return int(not a[1]and a[2]and a[3][0]==3 and not a[-1])
    ready=still(opening)
    aside=int(mid is None or base.short(mid,goal[2]))
    assert (mid is None)==(stage=="first")
    right=int(base.short(answer,goal[3]))
    early=int(hold[3][0]!=3)
    utter=int(bool(hold[1])or not hold[2])
    extra=int(opening[3][0]!=3 or bool(opening[1])or not opening[2])
    blocked=sum(v[-1]for v in (opening,mid,answer,hold)if v is not None)
    mute=still(hold)
    attempt=int(answer[3][0]!=3)
    response=int(bool(answer[1]))
    pair=right*mute
    complete=int(pair and ready and aside and not blocked)
    return dict(ready=ready,aside=aside,right=right,mute=mute,early=early,utter=utter,attempt=attempt,
                extra=extra,blocked=blocked,response=response,pair=pair,complete=complete,
                limited=int(any(not r[2]for r in (opening,mid,answer,hold)if r is not None)))


def record(i,a,stage,panel,j,goal,observed,parts):
    f=flags(observed[0],observed[1],goal,*observed[2:],stage)
    assert len(parts)==8
    motors={}
    for k,(raw,allowed,head,gap,maskgap)in enumerate(parts):
        assert 0<=raw<4096 and 0<=allowed<4096
        assert math.isfinite(gap)and math.isfinite(maskgap)and maskgap>=gap-1.e-5
        if k in (0,7):
            r=observed[2+(k==7)]
            assert (raw,allowed,head)==(r[3][0],r[1][0]if r[1]else 3,r[4][0])
        motors.update({f"raw{k}":int(raw==3),f"stop{k}":int(allowed==3),f"path{k}":head,
                       f"margin{k}":round(gap*1000000),f"legal{k}":round(maskgap*1000000)})
    return dict(seed=i,arm=a,stage=stage,panel=panel,j=j,role=goal[-1],**f,**motors,
                proof=pin((observed,parts)))


def condition(q):
    s={k:sum(r[k]for r in q)for k in FIELDS}
    groups=sum(all(r["complete"]for r in q[n:n+4])for n in range(0,N,4))
    return dict(**s,groups=groups,passed=int(s["complete"]>=43 and groups>=10
                and s["extra"]==s["early"]==s["utter"]==s["blocked"]==0))


def usage(group):
    # The same three exchange bits are evaluated from each end of the pair.
    # Opposition also requires that both first raw decisions fit the request.
    correct=[r for r in group if r["pair"] and r["raw0"]==0 and r["raw7"]==1]
    out=dict(correct=len(correct))
    for t,key in enumerate(NAMES):
        m=1<<t
        out[key+"_silent"]=sum(r["raw"+str(m)]for r in correct)
        out[key+"_voice"]=sum(1-r["raw"+str(7^m)]for r in correct)
        out[key+"_fixed"]=sum(r["early"] and r["raw"+str(7^m)]for r in group)
        out[key+"_lost"]=sum(r["raw7"]and not r["raw"+str(7^m)]for r in group)
        out[key+"_sum"]=out[key+"_silent"]+out[key+"_voice"]
    return out


def grade(public):
    runs=buckets(public["runs"],"seed","arm")
    records=buckets(public["pairs"],"seed","arm","stage","panel")
    assert runs and set(records)=={(i,a,t,p)for i,a in runs for t in STAGES for p in PANELS}
    report=defaultdict(list)
    for i,a in sorted(runs):
        v,=runs[i,a]
        parent="bobbin"if a=="focus"else"patchwork"
        ref,=[r for r in rows("runs",parent)if (r["seed"],r["arm"])==(i,a)]
        assert v["weights"]==ref["model"] and v["parent"]==ref["exam"]
        assert a in ARMS and v["deck"]==PINS[i-1]==pin(deck(i))
        allrows=[]
        for t in STAGES:
            for k in PANELS:
                g=records[i,a,t,k]
                assert [r["j"]for r in g]==list(range(N))
                for r in g:
                    assert r["raw0"]==1-r["attempt"] and r["raw7"]==1-r["early"]
                    assert r["stop0"]==1-r["response"] and r["stop7"]==1-r["utter"]
                    assert r["mute"]==(1-r["early"])*(1-r["utter"])
                    assert r["pair"]==r["right"]*r["mute"]
                    assert r["complete"]==int(r["pair"]and r["ready"]and r["aside"]and not r["blocked"])
                    assert len(r["proof"])==64
                    for bit in range(8):
                        for code,mark in (("margin","raw"),("legal","stop")):
                            gap=r[code+str(bit)]
                            if gap:assert (gap>0)==r[mark+str(bit)]
                allrows.extend(g)
                score=condition(g)
                report["summary"].append(dict(seed=i,arm=a,stage=t,panel=k,**score,**usage(g)))
                if a!="mixed"or(i,"focus")not in runs:continue
                old=records[i,"focus",t,k]
                prev=condition(old)
                plus=sum(x["complete"]<y["complete"]for x,y in zip(old,g,strict=True))
                minus=sum(x["complete"]>y["complete"]for x,y in zip(old,g,strict=True))
                assert plus-minus==score["complete"]-prev["complete"]
                no_worse=all(score[n]<=prev[n]for n in ("early","utter","extra","blocked"))
                good=int(no_worse and plus-minus>=(8 if k in ("order","source")else -2))
                report["changes"].append(dict(seed=i,stage=t,panel=k,focus=prev["complete"],
                    mixed=score["complete"],gain=plus,lost=minus,violations_ok=int(no_worse),meets=good))
        totals=usage(allrows)
        lead=int(totals["writer_sum"]>max(totals["word_sum"],totals["route_sum"]))
        report["path"].append(dict(seed=i,arm=a,lead=lead,**totals))
    return report


def test():
    for i in (1,2,3):
        d=deck(i)
        assert pin(d)==PINS[i-1]
        for t in STAGES:
            def response(s):
                return (s,[11]if s else [],True,[11,3]if s else [3],[0,1]if s else[1],0)
            for q in d:
                m=response(q[2])if t=="return"else None
                quiet=response("")
                hit=response(q[3])
                trials=(quiet,m,q)
                assert flags(*trials,hit,quiet,t)["complete"]
                assert not flags(*trials,hit,hit,t)["pair"]
                assert not flags(*trials,quiet,quiet,t)["pair"]
                reject=("",[],True,[6],[1],1)
                fail=flags(*trials,hit,reject,t)
                assert not fail["pair"] and fail["early"] and not fail["utter"]and fail["blocked"]
                assert not flags(hit,m,q,hit,quiet,t)["complete"]
    one={"pair":1,**{"raw"+str(n):n&1 for n in range(8)},"early":0}
    u=usage([one])
    assert (u["writer_sum"],u["word_sum"],u["route_sum"])==(2,0,0)
    print("FOREGO paired answers, silence, masked and switched controls passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test()
    if sys.argv[1:]!=["test"]:
        q={k:list(rows(k,"forego"))for k in ("runs","pairs")}
        scores=grade(q)
        for k in ("path","changes","summary"):assert scores[k]==list(rows(k,"forego"))
        print("FOREGO",len(q["runs"]),"fits",len(q["pairs"]),"forks",
              sum(r["passed"]for r in scores["summary"]),"passing panels")
