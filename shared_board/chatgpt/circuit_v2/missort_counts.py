"""MISSORT. Count each loss on its own history even when aggregate performance improves."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from intermission_counts import (buckets, rows, event, SUM, deck, pin, audit, PRIOR, PANELS, NO,
                                 FULL, comparison, summary)
from intermission_errors import count

ARMS=("coupled","value","opening","both")
RAW=("models","records","lines")
PANES=("seen","fresh","switched","both","all")
PAIRS=tuple(("coupled",a)for a in ARMS[1:])+(("value","both"),("opening","both"))


def extra(logs,i,left,right,idx):
    risk=dict(silences=0,invalids=0,expirations=0,wrong=0,opened=0,lost=0,
              miss=0,first_gain=0,first_loss=0,conserved=0,changed=0)
    def wrong(z):
        return z["raw"] and not (z["spoken"] and z["exact"] and z["stop"] and not z["invalid"])
    for n in idx:
        for x,y in zip(logs[i,left,n],logs[i,right,n],strict=True):
            assert (x["request"],x["role"])==(y["request"],y["role"])
            role=x["role"]
            risk["silences"]+=int(role in NO and x["quiet"] and not y["quiet"])
            risk["invalids"]+=max(0,y["invalid"]-x["invalid"])
            risk["expirations"]+=int(x["stop"] and not y["stop"])
            risk["changed"]+=int(role=="story" and x["response"]!=y["response"])
            if role!="route":continue
            risk["wrong"]+=int(wrong(y) and not wrong(x))
            risk["opened"]+=int(not x["raw"] and y["raw"])
            risk["lost"]+=int(x["raw"] and not y["raw"])
            risk["miss"]+=int(x["internal"] and not y["internal"])
            if x["internal"] and y["internal"]:
                risk["first_gain"]+=int(x["first_error"]==0 and y["first_error"]!=0)
                risk["first_loss"]+=int(x["first_error"]!=0 and y["first_error"]==0)
                risk["conserved"]+=int(x["values_exact"]==0 and y["values_exact"]==1)
    risk["risk_free"]=int(not any(risk[k] for k in ("silences","invalids","expirations","wrong")))
    return risk


def gate(i,a,changes,usable):
    base=lambda x:changes["coupled",a,x]
    all_visits=base("all")
    clear=int(all_visits["clear"] and all_visits["risk_free"])
    panel=int(min(base(k)["route_net"]for k in ("fresh","switched"))>=4)
    early=all_visits["first_gain"]-all_visits["first_loss"]
    # A disappearance of internal evidence cannot count as a repaired first word.
    whole=all_visits["first_old"]-all_visits["first_new"]
    first=int(min(early,whole)>=4)
    adds=int(a!="both" or min(changes[k,a,"both"]["route_net"] for k in ("value","opening"))>=2)
    passes=clear*panel*first*adds
    return dict(seed=i,arm=a,protected=clear,panel=panel,first=first,adds=adds,
                repair=passes,usable=usable,passes=passes*usable)


def total(models,records,lines):
    assert len(models)==len(set(m["seed"]for m in models))>0
    table=dict(scores=[],totals=[],outcomes=[],pairs=[],breakdown=[],changes=[],gates=[])
    logs=buckets(lines,"seed","arm","n")
    assert len(records)==len(logs)==len(models)*len(ARMS)*len(PRIOR)
    for m in models:
        i=m["seed"]
        assert m["deck"]==audit(i) and m["n"]==52775357
        pri,=[r for r in rows("models","intermission") if r["seed"]==i]
        assert m["package"]==pri["package"] and m["parent"]==pri["config"]
        here=[r for r in records if r["seed"]==i]
        assert pin(here)==m["records"] and pin([q for q in lines if q["seed"]==i])==m["lines"]
        references=[r for r in rows("outcomes","intermission") if r["seed"]==i and r["arm"]=="coupled"]
        assert len(references)==len(PRIOR)
        variants={}
        totals={}
        errors={}
        checks={}
        for a in ARMS:
            current=[]
            chosen=[v for v in here if v["arm"]==a]
            assert [v["n"]for v in chosen]==list(PRIOR)
            detail={}
            for n,v in enumerate(chosen):
                z=logs[i,a,n]
                assert v["computed"]+v["reused"]==len(z)*4
                point=tuple(v[k] for k in ("digest","ms","again","computed","reused"))
                assert checks.setdefault(n,point)==point
                for u0,u in zip(logs[i,"coupled",n],z,strict=True):
                    assert 0<=u["value"]<=2000001 and 0<=u["opening"]<=22000001
                    if a in ("coupled","value"):assert u["opening"]==0
                    if a in ("coupled","opening"):assert u["value"]==0
                    if u["neutral"]:assert u["value"]==u["opening"]==0
                    if u["before"]==u0["before"]:
                        assert u["selected"]==u0["selected"]
                        if u0["neutral"]:assert u["signature"]==u0["signature"]
                q=event(dict(seed=i,arm=a),deck(i)[n],v,z)
                if a=="coupled":assert q==references[n]
                if n in FULL:
                    r,=[e for e in z if e["role"]=="route"]
                    assert r["internal"]==int(r["values_exact"]>=0)
                    detail[n]=dict(r,start=r["raw"],answer=q["route"],
                                   desired=r["target"],correct_order=q["stage"])
                current.append(q)
            ps,sc,tot=summary(i,a,current)
            table["scores"].extend(sc)
            table["pairs"].extend(ps)
            table["outcomes"].extend(current)
            table["totals"].append(tot)
            variants[a]=current
            totals[a]=tot
            for name in PANES[:-1]:
                index=PANELS[name]
                entry=count([detail[n]for n in index],name)
                table["breakdown"].append(entry)
                errors[a,name]=sum(detail[n]["first_error"]==0 for n in index)
            errors[a,"all"]=errors[a,"both"]
        changes={}
        for left,right in PAIRS:
            for panel in PANES:
                ns=PANELS[panel]
                delta=comparison(variants[left],variants[right],ns)
                more=extra(logs,i,left,right,ns)
                r=dict(seed=i,base=left,arm=right,panel=panel,first_old=errors[left,panel],
                       first_new=errors[right,panel],**delta,**more)
                changes[left,right,panel]=r
                table["changes"].append(r)
        for a in ARMS[1:]:
            table["gates"].append(gate(i,a,changes,totals[a]["usable"]))
    return table


def verify():
    result=total(**{k:list(rows(k,"missort")) for k in RAW})
    for k,r in result.items():assert list(rows(k,"missort"))==r,k
    for r in result["breakdown"]:
        if r["panel"]=="both":
            print("MISSORT",*[r[k]for k in ("seed","arm","internal","retained","delivered","wrong_first","silent","suffix")])
    for r in result["gates"]:print("MISSORT gate",*r.values())


if __name__=="__main__":
    verify()
