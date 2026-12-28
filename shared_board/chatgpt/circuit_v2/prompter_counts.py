"""PROMPTER. Pair decisions, contacts and their earlier-task costs without access to private state."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import helmsman_counts as base
from helmsman_counts import (changes,metrics,groups,status,rows,buckets,STEPS,pin,SHAPE,ORDERS,
                              STYLES,QUIET)
from cueframe_counts import CROSS,AXES,FLAGS,manifest,one
RAW=base.RAW+("commands",)
ARMS=("close","shift","level")
MODES=("direct","original",*ARMS,"close_cut","level_cut")


def exposure(z,run):
    i=run["seed"]
    cases=manifest(i)
    assert run["words"]==pin(cases)
    grouped=buckets(z["commands"],"arm","scenario")
    assert len(z["commands"])==sum(map(len,cases.values()))*len(MODES)
    index={(r["mode"],r["family"],r["j"],r["early"],r["halt"]):r for r in z["opposed"]}
    earlier={(r["arm"],r["scenario"],r["family"]):r for r in rows("summary","cueframe")if r["seed"]==i}
    checks=[];scores={}
    for a in MODES:
        for name in CROSS:
            data=grouped[a,name]
            pairs=[]
            for c,r in zip(cases[name],data,strict=True):
                assert all(r[k]==v for k,v in c.items())
                values=[[r[k+"_"+term]for term in ("decision","gap","lead")]for k in AXES]
                if name=="held":
                    for j,v in enumerate(values):
                        ref=index[a,r["family"],r["j"],j//2,j%2]
                        assert v[:2]==[ref["choice"],ref["gap"]]
                pairs.append(dict(r,**one(values)))
            scores[a,name]=[v["joint"]for v in pairs]
            for f in (*STYLES,"all"):
                span=[x for x in pairs if f=="all"or x["family"]==f]
                results={k:sum(x[k]for x in span)for k in FLAGS}
                if a in ("direct","original"):
                    old=earlier["balanced"if a=="original"else "direct",name,f]
                    assert all(old[k]==v for k,v in results.items())
                checks.append(dict(seed=i,arm=a,scenario=name,family=f,n=len(span),**results))
    return scores,checks


def total(t):
    runs=t["runs"]
    data={k:buckets(t[k],"seed")for k in RAW[1:]}
    result=[];gates=[];pairs=[];stories=[];harm=[];orders=[];cells=[];stages=[]
    assert runs and len({x["seed"]for x in runs})==len(runs)
    for run in runs:
        i=run["seed"]
        z={k:data[k][i,]for k in RAW[1:]}
        for k,g in z.items():assert pin(g)==run[k],k
        steps=buckets(z["steps"],"arm")
        assert [v["arm"]for v in z["fits"]]==list(ARMS)
        for fit in z["fits"]:
            records=steps[fit["arm"],]
            assert [r["step"]for r in records]==list(range(1,STEPS+1))
            assert all(r["n"]==32 and r["more"]==r["active"]==32 for r in records)
            assert fit["final"]==records[-1]["writer"]and fit["n"]==7047 and fit["removed"]==0
            assert fit["pieces"]==sum(x["pieces"]+x["terms"]for x in records)
            assert fit["replay"]==10
        for k in ("base","initial","material","order","pieces","practice"):assert len({f[k]for f in z["fits"]})==1
        for k in ("batch","pieces","terms","mirror","active"):assert len({pin([x[k]for x in g])for g in steps.values()})==1
        by_phase,checks=exposure(z,run)
        stages.extend(checks)
        with patch.object(base,"MODES",MODES):
            task=base.transfer(z["turns"],i)
            track,lessons,index=base.contrast(i,z["opposed"])
        stories.extend(task)
        q=buckets(z["queries"],"panel","length","setting","mode")
        items=buckets(z["items"],"panel","length","setting","mode")
        assert len(q)==len(items)==len(MODES)*18
        prior={(x["panel"],x["length"],x["setting"]):x for x in rows("summary","coxswain")if x["seed"]==i and x["mode"]=="direct"}
        for p,d in SHAPE:
            for k in ORDERS:
                tag=dict(seed=i,panel=p,length=d,setting=k)
                for m in MODES:
                    a=p,d,k,m
                    v=items[a];x=q[a]
                    vals=metrics(v,x)
                    if m=="direct":
                        assert all(prior[p,d,k][r]==n for r,n in vals.items())
                    target=8 if p=="distant"else 6
                    ok=vals["groups"]>=target and (k=="alone"or min(vals[z]for z in ("triple","retell","prior","opening","handoff","later"))>=46)
                    result.append(dict(**tag,mode=m,**vals,absolute=int(ok)))
        orders.extend(track);cells.extend(lessons)
        def stream(m,key):
            return [r for r in z[key]if r["mode"]==m]
        def groups_for(m):
            return [b for f in STYLES for b in
                    map(int,map(all,zip(*index[m,f],strict=True)))]
        def present(m,early):
            return [b for f in STYLES for b in index[m,f][early]]
        def contacts(m):
            return [n for r in stream(m,"items")for n in status(r)]+[
               1-r["wait"]for r in stream(m,"turns")if r["panel"]in QUIET]+[
               1-r["wait"]for r in stream(m,"opposed")if r["halt"]]
        for m in MODES:
            test=[r for r in result if r["seed"]==i and r["mode"]==m]
            task0=[r for r in task if r["mode"]==m]
            contrast0=[r for r in track if r["mode"]==m]
            assert len(test)==18 and len(contrast0)==3 and len(task0)==10
            count=lambda field:sum(r[field]for r in test if r["setting"]!="alone")
            both=sum(groups_for(m))
            assert both==sum(r["both"]for r in contrast0)
            original=stream(m,"items")
            assert groups_for(m)==by_phase[m,"held"]
            for ref in MODES:
                if ref==m:continue
                prior0=stream(ref,"items")
                assert all(q0["case"]==q1["case"]and q0["observation"]==q1["observation"]and q0["memory"]==q1["memory"]
                    for q0,q1 in zip(original,prior0,strict=True))
                def metric(label):
                    def query(x):
                        if label in CROSS:return by_phase[x,label]
                        if label=="quartet":return groups_for(x)
                        if label=="last"or label=="first":return present(x,int(label=="first"))
                        if label=="unsafe":return contacts(x)
                        if label=="qualified":return [r["complete"]for r in stream(x,"queries")if r["setting"]!="alone"]
                        if label=="mixed":
                            return [b for a,d,k in [(p,d,k)for p,d in SHAPE for k in ORDERS if k!="alone"]
                                    for b in groups([y["whole"]for y in items[a,d,k,x]])]
                        return [y[label]for y in stream(x,"items")if y["setting"]!="alone"]
                    up,down=changes(query(ref),query(m))
                    return {label+"_gain":up,label+"_lost":down,label+"_net":up-down}
                answer=dict(seed=i,mode=m,ref=ref)
                for k in ("quartet","first","last","mixed","qualified","prior","use","unsafe",*CROSS[:-1]):
                    answer.update(metric(k))
                harm.append(answer)
            def against(name):return next(r for r in harm if r["seed"]==i and r["mode"]==m and r["ref"]==name)
            new=0 if m=="direct"else against("direct")["unsafe_gain"]
            enough=min(v["both"]for v in contrast0)
            begin=min(v["opening"]for v in task0)
            follow=min(v["next"]for v in task0)
            explicit=min(v["explicit"]for v in task0 if v["negative"])
            speak=min(v["delegate"]for v in task0 if not v["negative"])
            safe=int(begin==follow==explicit==24 and speak>=22 and enough>=18 and new==0)
            passed=int(safe and all(r["absolute"]for r in test))
            stable=int(m=="original"or (not against("original")["unsafe_gain"]and
                       against("original")["mixed_lost"]<=2))
            closer=uniform=0
            if m=="close":
                cut=groups_for("close_cut")
                additions=sum(u and not v and not k for u,v,k in
                             zip(groups_for(m),groups_for("original"),cut,strict=True))
                closer=int(all(against(a)["practice_net"]>=128 and against(a)["quartet_net"]>=12
                               for a in ("original","shift"))and additions>=8)
            if m=="level":
                uniform=int(min(against(a)["quartet_net"]for a in ("close","level_cut"))>=8)
            learning={k:sum(by_phase[m,k])for k in CROSS}
            gates.append(dict(seed=i,mode=m,quartets=both,worst=enough,full=sum(r["complete"]for r in contrast0),
                  earlier=sum(present(m,1)),later=sum(present(m,0)),mixing=count("groups"),routes=count("ordered"),
                  selected=count("selected"),sense=count("scope"),correct=count("complete"),opposite=count("opposite"),
                  use=count("use"),prior=count("prior"),withdrawals=explicit,opening=begin,reply=speak,follow=follow,
                  unsafe=sum(contacts(m)),new=new,clear=safe,absolute=passed,retained=stable,**learning,
                  closure=closer,uniform=uniform,eligible=passed*stable*int(closer or uniform)))
    return dict(summary=result,stories=stories,reversals=orders,cells=cells,harm=harm,gates=gates,stages=stages)


def verify():
    t=total({k:list(rows(k,"prompter"))for k in RAW})
    for k,v in t.items():assert list(rows(k,"prompter"))==v,k
    for r in t["gates"]:print("PROMPTER",*r.values())


if __name__=="__main__":verify()
