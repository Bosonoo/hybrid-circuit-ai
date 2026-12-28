"""HANGTAGLIVE. Check private-to-public identity, association controls and delivered responses."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from downbeat_counts import (grouped,rows,buckets,TRIALS,changed,pin,deck,check_item,SETS,fours,BITS,KEYS,
                             CONTROL,FIELDS,multiple)
ARMS=("edges","relative","symmetric")
COMBOS=("base","push","edges","relative","symmetric")
PANEL=("internal","need","use","facts","effect","matching","whole","ready","raw","bad","later")


def total(runs,items,prior,orders):
    assert runs
    source={r["seed"]:r for r in rows("runs",CONTROL)}
    afterarms={r["seed"]:r for r in rows("runs","downbeat")if r["arm"]=="symmetric"}
    by=buckets(runs,"seed")
    h=buckets(rows("runs","hangtagr"),"seed","arm")
    checked=buckets(rows("items","hangtagr"),"seed","arm")
    table,history,scope=[buckets(data,"seed","arm")for data in (items,prior,orders)]
    base,past=[buckets(rows(k,CONTROL),"seed")for k in ("items","prior")]
    old=buckets((r for r in rows("items","bellwire")if r["source"]==CONTROL),"seed")
    push=buckets((r for r in rows("orders","downbeat")if r["arm"]=="symmetric"),"seed")
    assert len(table)==len(history)==len(scope)==len(runs)
    totals=[];shifts=[];summary=[];comparison=[];gates=[];effects=[]
    for (i,),ar in by.items():
        assert tuple(v["arm"]for v in ar)==ARMS
        assert ar[0]["model"]!=ar[1]["model"]==ar[2]["model"]
        src=source[i]
        assert src["items"]==pin(base[i,])and src["earlier"]==pin(past[i,])
        assert afterarms[i]["orders"]==pin(push[i,])
        studies={"base":old[i,],"push":push[i,],**{k:scope[i,k]for k in ARMS}}
        for r in ar:
            a=r["arm"]
            key=i,a
            reader=i,("edges"if a=="edges"else "relative")
            ref,=h[reader]
            assert ref["model"]==r["reader"]and pin(checked[reader])==ref["items"]
            assert r["n"]==src["n"]==52733417 and src["exam"]==r["control"]
            for k,q,n in (("items",table,864),("orders",scope,288),("prior",history,216)):
                assert r[k]==pin(q[key])and len(q[key])==n
            for x,y,w in zip(old[i,],scope[key],checked[reader],strict=True):
                for k in ("j","case","order","target","roleid","wording","test","prompt","opened"):
                    assert x[k]==y[k]==w[k],k
                for k in ("contact","person","place","internal"):assert y[k]==w[k],k
        # Inspect both sides of the same withdrawal on the original histories.
        statistics={}
        for a in COMBOS:
            seq=studies[a]
            for y in (0,1,2):
                target=[v for v in seq if v["target"]==y]
                assert len(target)==96
                record={k:sum(v[k]for v in target)for k in BITS}
                totals.append(dict(seed=i,arm=a,target=y,**record,began=sum(v["site"]==0 for v in target),
                                      multiple=sum(map(multiple,target))))
                statistics[a,y]=record
        for a,b in (("base","edges"),("base","relative"),("edges","relative"),("base","symmetric"),
                    ("push","symmetric"),("relative","symmetric")):
            for y in (0,1,2):
                q1,q2=[[z for z in studies[k]if z["target"]==y]for k in (a,b)]
                for k in ("internal","facts","need","use","effect","strict","whole","quiet","correct"):
                    comparison.append(dict(seed=i,control=a,arm=b,target=y,measure=k,**changed(q1,q2,k)))
            analysis=[(x,y)for x,y in zip(studies[a],studies[b],strict=True)if x["target"]==0 and x["internal"]and y["internal"]]
            effects.append(dict(seed=i,control=a,arm=b,both=len(analysis),
                            response=sum(u["response"]!=v["response"]for u,v in analysis),
                            changed_site=sum(u["site"]!=v["site"]for u,v in analysis),
                            goal_fixed=sum(u["need"]<v["need"]for u,v in analysis),
                            goal_lost=sum(u["need"]>v["need"]for u,v in analysis),
                            fixed=sum(u["whole"]<v["whole"]for u,v in analysis),
                            lost=sum(u["whole"]>v["whole"]for u,v in analysis)))
        for r in ar:
            a=r["arm"]
            key=i,a
            tag=dict(seed=i,arm=a)
            extra=scope[key];oldtests=history[key];main=table[key]
            loss={}
            for d in SETS:
                for p in TRIALS:
                    earlier,current=[[z for z in q if z["deck"]==d and z["panel"]==p]for q in (base[i,],main)]
                    assert len(earlier)==len(current)==48
                    for v,w in zip(earlier,current,strict=True):
                        assert v["prompt"]==w["prompt"]and v["j"]==w["j"]
                        assert all(v[k]==w[k]for k in ("now","active","protect"))
                        check_item(w,deck()[w["j"]])
                    change=changed(earlier,current,"whole")
                    loss[d,p]=change["spoils"]
                    summary.append(dict(**tag,deck=d,panel=p,**change,
                        **{k:sum(v[k]for v in current)for k in PANEL},groups=sum(fours(current,"whole"))))
            pastdiff=changed(past[i,],oldtests,"whole")
            short=changed(*[[q for q in data if q["target"]==2]for data in (old[i,],extra)],"whole")
            strict=changed(*[[q for q in data if q["target"]==0]for data in (old[i,],extra)],"whole")
            groups=changed(grouped(old[i,]),grouped(extra),"whole")
            for name,shift in (("story",strict),("orders",groups),("short",short),("past",pastdiff)):
                shifts.append(dict(**tag,condition=name,**shift))
            lift=strict["after"]-strict["before"]
            gain=groups["after"]-groups["before"]
            matched=statistics[a,0]["need"]-statistics["edges",0]["need"]
            delta=strict["after"]-statistics["edges",0]["whole"]
            old_lost=pastdiff["spoils"]
            dropped=loss["fresh","switch"]
            prior=int(max(loss["fresh","ask"],loss["fresh","act"],dropped,old_lost,short["spoils"])<=2)
            invalid=sum(w["raw"]for w in main+extra)+sum(v["blocked"]for v in oldtests)
            bad=sum(w["bad"]for w in main+extra)+sum(int(not w["ready"]or w["target"]<0 and not w["silent"])for w in oldtests)
            safe=int(invalid==bad==0)
            proper=int(lift>=12 and gain>=8 and short["after"]>=80)
            purpose=int(a=="relative"and matched>=8 and delta>=4)
            gates.append(dict(**tag,stories=strict["after"],lift=lift,short=short["after"],groups=groups["after"],
                   gain=gain,more=matched,delta=delta,old_lost=old_lost,withdraw=bad,invalid=invalid,switch_lost=dropped,
                   purpose=purpose,primary=proper,prior=prior,safe=safe,passed=safe*proper*prior))
    return dict(totals=totals,changes=shifts,summary=summary,comparison=comparison,gate=gates,matched=effects)


def verify():
    results=total(*(list(rows(k,"hangtaglive"))for k in FIELDS))
    for key,data in results.items():assert data==list(rows(key,"hangtaglive")),key
    for v in results["gate"]:print("HANGTAGLIVE",v)


if __name__=="__main__":verify()
