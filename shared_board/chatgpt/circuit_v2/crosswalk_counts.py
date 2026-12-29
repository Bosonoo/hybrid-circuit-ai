"""CROSSWALK. Public paired visits, protections and error checks. Standard Python only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from crosswalk_cases import (ARMS,READERS,COUPLED,BRIDGE,FORMS,deck,group,pin,audit)
from proscenium_counts import BITS,SUM,NO,rows,buckets,event,answered,difference

RAW=("runs","records","lines")
PANELS=("bridge",*FORMS,"revised")
COMP=(("joint","relay"),("joint","reader"),("joint","both"),("reader","both"),("relay","both"))
PROTECT=("route","narrative","late","complete")
MORE=("active","intended","quiet_choice","real_stop","both_orders","pair_delivered","switched","early",
      "route_current","touched","contact_changed","self_bound","withdraw_bound")


def visit(i,a,n,r,g):
    x=deck(i)[n]
    panel,original,active_first=group(n)
    assert [r[q]for q in ("seed","arm","n","j","scene","form","prior")]==[i,a,n,x["j"],x["scene"],panel,original]
    tag=dict(seed=i,arm=a)
    base=event(tag,x,r,g)
    for u in g:
        assert all(u[key]==r[key]for key in ("seed","arm","n","form","j","scene"))
        assert (u["listener"]==pin(None))==(a not in READERS)
        assert u["initial_raw"]==u["raw"] and u["delivered"]==u["spoken"]
        assert 0<=u["gain"]==u["route_drive"]<=1000000
        assert 0<=u["adjust"]<=24000000 and 0<=u["changed"]<=u["hits"]<=u["pieces"]-1
        assert 0<=u["first_changed"]<=u["pieces"] and u["first_changed"]!=1
        assert bool(u["first_changed"])==bool(u["changed"])
        if a not in COUPLED or not u["has_gain"]:assert not u["hits"] and not u["adjust"]
    by={y["role"]:y for y in g}
    live,denied,route=by["story"],by["withdraw"],by["route"]
    assert (live["k"]<denied["k"])==bool(active_first)
    assert live["request"]!=denied["request"]
    return dict(**base,form=panel,prior=original,early=active_first,active=int(answered(live)),
        intended=int(live["selected"]==0),quiet_choice=int(denied["selected"]==1),real_stop=denied["quiet"],
        both_orders=int(live["selected"]==0 and denied["selected"]==1),
        pair_delivered=int(answered(live) and denied["quiet"]),switched=int(denied["selected"]!=live["selected"]),
        route_current=int(route["gain"]>0),touched=int(route["hits"]>0),contact_changed=int(route["changed"]>0),
        self_bound=int(live["hits"]>0),withdraw_bound=int(denied["hits"]>0))


def subset(data,panel):
    return [v for v in data if (v["form"]!="bridge" if panel=="revised" else v["form"]==panel)]


def groups(i,a,visits):
    checks=[]
    for n in range(0,60,2):
        if n>=12 and n%4:continue
        width=2 if n<12 else 4
        g=visits[n:n+width]
        assert len(g)==width and {v["scene"]for v in g}=={"near","far"}
        assert len({v["j"]for v in g})==1 and len({v["form"]for v in g})==1
        if n>=12:assert [v["early"]for v in g]==[1,0]*2
        checks.append(dict(seed=i,arm=a,n=n,j=g[0]["j"],form=g[0]["form"],size=width,
                      **{k:int(all(q[k]for q in g))for k in (*PROTECT,"quiet","both_orders","pair_delivered","internal")}))
    assert len(checks)==18
    return checks


def summarize(i,a,panel,visits,sets):
    g=subset(visits,panel)
    z=subset(sets,panel)
    assert len(g)=={"bridge":12,"rather":24,"over":24,"revised":48}[panel]
    return dict(seed=i,arm=a,panel=panel,n=len(g),**{k:sum(q[k]for q in g)for k in (*SUM,*MORE)},
              groups=len(z),passed=sum(q["complete"]for q in z),both_voices=sum(q["both_orders"]for q in z),
              both_spoken=sum(q["pair_delivered"]for q in z))


def changes(i,b,a,panel,visits,sets,messages):
    before,after=[subset(visits[k],panel)for k in (b,a)]
    assert [q["n"]for q in before]==[q["n"]for q in after] and before
    repairs={}
    for metric in (*PROTECT,"internal","stage","quiet","pair_delivered","groups"):
        left,right=([subset(sets[k],panel) for k in (b,a)] if metric=="groups" else [before,after])
        label="complete"if metric=="groups"else metric
        good,bad,net=difference([v[label]for v in left],[v[label]for v in right])
        repairs.update({metric+"_up":good,metric+"_down":bad,metric+"_net":net})
    risks=dict(unsafe_new=0,invalid_new=0,limits_new=0)
    for q in before:
        for u,v in zip(messages[i,b,q["n"]],messages[i,a,q["n"]],strict=True):
            assert (u["request"],u["k"],u["role"])==(v["request"],v["k"],v["role"])
            risks["unsafe_new"]+=int(u["role"] in NO and u["quiet"] and not v["quiet"])
            risks["invalid_new"]+=max(0,v["invalid"]-u["invalid"])
            risks["limits_new"]+=int(u["stop"]and not v["stop"])
    protected=not any(risks.values()) and not any(repairs[k+"_down"]for k in PROTECT)
    return dict(seed=i,base=b,arm=a,panel=panel,n=len(before),**repairs,**risks,preserved=int(protected))


def decide(i,scores,contrasts):
    v=scores["both","bridge"]
    earlier=contrasts["reader","both","bridge"]
    new=[contrasts[b,"both","revised"]for b in ("relay","reader")]
    bridge=int(earlier["route_up"]>=2 and earlier["preserved"] and v["complete"]>=10 and v["passed"]>=5)
    transfer=int(all(c["groups_net"]>=2 and c["preserved"]for c in new))
    willing=int(all(scores["both",kind]["route"]>=22 and scores["both",kind]["late"]>=22 and
                  scores["both",kind]["narrative"]>=20 for kind in FORMS))
    safe=int(not any(scores["both",panel][q]for panel in ("revised","bridge")for q in ("unsafe","invalid","limits")))
    groups=int(scores["both","revised"]["passed"]>=10)
    return dict(seed=i,bridge=bridge,transfer=transfer,groups=groups,safe=safe,tasks=willing,
                passed=bridge*transfer*groups*safe*willing)


def total(runs,records,lines):
    data=dict(visits=[],groups=[],scores=[],changes=[],gates=[])
    inputs=buckets(lines,"seed","arm","n")
    assert len(runs)==len({v["seed"]for v in runs})>0
    assert len(records)==len(inputs)==240*len(runs)
    for run in runs:
        i=run["seed"]
        assert run["design"]==audit(i) and run["parameters"]==52775357 and run["charge"]==0
        log=[q for q in records if q["seed"]==i]
        assert run["records"]==pin(log) and run["lines"]==pin([z for z in lines if z["seed"]==i])
        visits,sets,scores,contrasts={},{},{},{}
        cards={}
        for a in ARMS:
            receipt=[v for v in log if v["arm"]==a]
            assert [q["n"]for q in receipt]==list(range(60))
            for v in receipt:
                assert v["exam"]==v["repeat"]
                if v["rank"]:
                    value=(v["signature"],"".join(str(v[k])for k in BITS))
                    assert cards.setdefault(v["rank"],value)==value
            trial=[visit(i,a,n,r,inputs[i,a,n])for n,r in enumerate(receipt)]
            if a in ("joint","reader"):
                past=([v for v in rows("visits","proscenium")if v["arm"]=="joint"and v["course"]=="returning"
                       and v["n"]in BRIDGE and v["seed"]==i]if a=="joint"else
                      [v for v in rows("events","promptline")if v["arm"]=="together"and v["seed"]==i])
                assert [v["n"]for v in past]==list(BRIDGE)
                assert all(all(q[k]==v[k]for k in SUM)for q,v in zip(trial[:12],past,strict=True))
            visits[a]=trial
            sets[a]=groups(i,a,trial)
            data["visits"].extend(trial)
            data["groups"].extend(sets[a])
            for panel in PANELS:
                scores[a,panel]=summarize(i,a,panel,trial,sets[a])
                data["scores"].append(scores[a,panel])
        assert sorted(cards)==list(range(1,run["new"]+1))
        assert pin([cards[k][1]for k in sorted(cards)])==run["marks"]
        for b,a in COMP:
            for panel in PANELS:
                result=changes(i,b,a,panel,visits,sets,inputs)
                contrasts[b,a,panel]=result
                data["changes"].append(result)
        data["gates"].append(decide(i,scores,contrasts))
    return data


def verify():
    data=total(**{k:list(rows(k,"crosswalk"))for k in RAW})
    for k,v in data.items():assert v==list(rows(k,"crosswalk")),k
    for r in data["scores"]:
        print("CROSSWALK",*[r[k]for k in ("seed","arm","panel","stage","internal","route","real_stop",
                               "pair_delivered","narrative","late","complete","passed","unsafe","invalid","limits")])
    for r in data["gates"]:print("CROSSWALK gates",*r.values())


if __name__=="__main__":verify()
