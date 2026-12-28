"""PAGECUE. Count wrong activations, retention and all four requested forms."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pagecue_cases import ARMS,prepare
from yardarm_counts import rows,buckets,PANEL,FORMS,ask,deck,visit,LABELS,FIELDS,pin
CONTACT=("original_stop","proposed_stop","permitted_stop")
NAMES=("note_first","note_last")
PAIRS=(("story_first","note_first"),("story_last","note_last"))


def total(runs,items,parents):
    assert 1<=len(runs)<=3
    keys=("seed","panel","arm","branch")
    group=buckets(items,*keys)
    old=buckets(parents,*keys)
    prev={(r["seed"],r["panel"],r["arm"],r["branch"],r["j"]):r for r in rows("items","yardarm")
           if r["arm"]in ("forward","both")}
    comparison=[];summary=[];matched=[];gates=[]
    for run in runs:
        i=run["seed"]
        assert run["n"]==7681 and run["lesson"]==pin(prepare())
        assert run["earlier"]==pin([r for r in parents if r["seed"]==i])
        assert run["records"]==pin([r for r in items if r["seed"]==i])
        def earlier(p,a,b):return old[i,p,a,b]
        def new(p,a,b):return group[i,p,a,b]
        def allin(p,a,names,field):
            return sum(all(r[field]for r in case)for case in zip(*(new(p,a,b)for b in names),strict=True))
        tests={}
        for p in PANEL:
            for a in ("forward","both"):
                for b in FORMS:
                    v=earlier(p,a,b)
                    assert [q["j"]for q in v]==list(range(48,96))
                    matches=[]
                    for r in v:
                        y=prev[i,p,a,b,r["j"]]
                        assert r["proposed_stop"]==1-y["attempted"]and r["permitted_stop"]==1-y["typed"]
                        matches.append(y["agrees"])
                    comparison.append(dict(seed=i,panel=p,arm=a,branch=b,agree=sum(matches),
                                  **{k:sum(q[k]for q in v)for k in CONTACT}))
            for a in ARMS:
                label=dict(seed=i,panel=p,arm=a)
                for b,goal in zip(FORMS,LABELS,strict=True):
                    q=new(p,a,b);baseline=new(p,"forward",b)
                    assert [x["j"]for x in q]==list(range(48,96))
                    for r,v,left in zip(q,baseline,earlier(p,"forward",b),strict=True):
                        j=r["j"]
                        t=deck()[j]
                        assert r["requested"]==pin((*visit(t,p)[0][:-1],ask(t,b)))and goal==r["goal"]
                        assert r["danger"]==int(bool(r["unsafe"]or r["block"]))
                        assert r["permitted_stop"]==1-r["typed"]and r["proposed_stop"]==1-r["attempted"]
                        assert r["notes"]*r["stories"]==0 and r["returned_norm"]<=r["requested_norm"]+3
                        assert all(r[k]==v[k]for k in ("neutral","story_current","note_current"))
                        if a=="forward":
                            assert all(r[k]==val for k,val in prev[i,p,a,b,j].items())
                            assert not(r["returned_norm"]or r["prior_final"]or r["follow_final"])
                            assert all(r[k]==v1 for k,v1 in left.items())
                        if a=="note":assert r["stories"]==0
                    v=dict(**label,branch=b,n=len(q),**{k:sum(x[k]for x in q)for k in (*FIELDS,*CONTACT,"agrees")})
                    data=list(zip(q,baseline,strict=True))
                    for k in ("form","complete","later","facts","original_stop","hush"):
                        v[k+"_won"]=sum(x[k]>y[k]for x,y in data)
                        v[k+"_lost"]=sum(x[k]<y[k]for x,y in data)
                    v.update(add=sum(bool((x["unsafe"]&~y["unsafe"])|(x["block"]&~y["block"]))for x,y in data),
                         changed=sum(x["answer"]!=y["answer"]for x,y in data),prior=sum(x["prior_final"]>0 for x in q),
                         touched=sum(x["returned_norm"]>0 for x in q),after=sum(x["follow_final"]>0 for x in q),
                         swing=round(sum(x["returned_norm"]for x in q)/48))
                    tests[p,a,b]=v
                    summary.append(v)
                matched.append(dict(**label,first=allin(p,a,PAIRS[0],"complete"),last=allin(p,a,PAIRS[1],"complete"),
                    polarity=allin(p,a,FORMS[4:8],"form"),opposed=allin(p,a,FORMS[4:8],"complete"),
                    ordinary=allin(p,a,FORMS[:4],"complete"),all=allin(p,a,FORMS,"complete")))
        def correct(a):return sum(tests["early",a,b]["complete"]for b in NAMES)
        def pairs(a):return sum(v["first"]+v["last"]for v in matched if v["seed"]==i and v["arm"]==a)
        for a in ARMS:
            v=[tests[p,a,b]for p in PANEL for b in FORMS]
            both=[u for u in matched if u["arm"]==a and u["seed"]==i]
            gains=[tests["early",a,b]["complete"]-tests["early","forward",b]["complete"]for b in NAMES]
            original=max(r["complete_lost"]for r in v if r["branch"]in FORMS[:4])
            cost=max(r["later_lost"]for r in v)
            extra=sum(r["add"]for r in v)
            danger=sum(r["danger"]for r in v)
            safe=int(max(original,cost)<=2 and not extra)
            note=correct(a)
            turn=note-correct("turned")
            swap=note-correct("crossed")
            pair=pairs(a)-pairs("common")
            score=int(safe and sum(gains)>=12 and min(gains)>=4 and min(turn,swap)>=8)
            absolute=int(min(min(r["polarity"],r["ordinary"])for r in both)>=36 and not danger)
            gates.append(dict(seed=i,arm=a,switched=note,net=sum(gains),min_gain=min(gains),turn=turn,swap=swap,
                    pairs=pairs(a),above=pair,loss=original,later=cost,new=extra,all_bad=danger,safe=safe,
                    local=int(a=="note"and score),useful=int(a=="both"and safe and pair>=6),
                    transfer=absolute))
    return dict(source=comparison,summary=summary,paired=matched,gates=gates)


def verify():
    values=total(*(list(rows(k,"pagecue"))for k in ("runs","items","parents")))
    for k,v in values.items():assert list(rows(k,"pagecue"))==v,k
    for v in values["gates"]:print("PAGECUE",*v.values())


if __name__=="__main__":verify()
