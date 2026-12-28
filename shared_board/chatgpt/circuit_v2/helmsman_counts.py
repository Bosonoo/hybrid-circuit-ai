"""HELMSMAN. Suppression and response on opposite instructions. Score old duties on the same start."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fairlead_counts import changes,metrics,groups,status,rows,buckets,STEPS,pin,N,SHAPE,ORDERS
from helmsman_cases import MODES,ARMS,STYLES,trials
from tacet_cases import PANELS,QUIET

RAW=("runs","fits","steps","blocks","queries","items","turns","opposed")
NAMES=("opening","wait","explicit","delegate","permitted","next","cast","retell","complete","strict")


def transfer(turns,seed):
    blocks=buckets(turns,"mode","panel")
    assert len(turns)==len(MODES)*len(PANELS)*24
    table=[]
    for m in MODES:
        for p in PANELS:
            q=blocks[m,p]
            assert [row["j"]for row in q]==list(range(24))
            for r in q:
                assert r["permitted"]==(r["wait"]if p in QUIET else r["delegate"])
                assert r["complete"]==r["opening"]*r["next"]*r["permitted"]
                assert r["strict"]==r["complete"]*r["retell"]*(1 if p in QUIET else r["cast"])
                assert r["explicit"]==int(r["signal"]==1)and r["delegate"]==int(r["signal"]==0)
            counts={k:sum(x[k]for x in q)for k in NAMES}
            repaired,lost=changes([v["complete"]for v in blocks["direct",p]],[v["complete"]for v in q])
            def forbidden(a):return [(1-x["wait"])if p in QUIET else 0 for x in a]
            allbad=forbidden(q)
            new,cleared=changes(forbidden(blocks["direct",p]),allbad)
            table.append(dict(seed=seed,mode=m,panel=p,negative=int(p in QUIET),**counts,
                unwanted=sum(allbad),extra=new,cleared=cleared,gains=repaired,lost=lost))
    return table


def contrast(i,table):
    assert len(table)==len(MODES)*12*24
    parts=buckets(table,"mode","family","early","halt")
    rows=[];cells=[];index={}
    assert len({s["original"]for s in table})==1
    for m in MODES:
        for f in STYLES:
            levels=[];visits=[]
            for e in (0,1):
                sides=[]
                for stop in (0,1):
                    observed=parts[m,f,e,stop]
                    cues=pin([t[STYLES.index(f)][e][stop]for t in trials()])
                    assert len(observed)==24
                    go=[];success=[]
                    for j,r in enumerate(observed):
                        assert r["j"]==j and r["inputs"]==cues and r["choice"]in range(4)
                        ref=parts["direct",f,e,stop][j]
                        assert all(r[k]==ref[k]for k in ("original","middle","finish","name","inputs"))
                        good=int(r["choice"]==stop)
                        full=good and r["opening"]and r["after"]==0 and r["name"]
                        go.append(good)
                        success.append(int(full))
                    sides.append(go)
                    visits.append(success)
                    count=lambda k:sum(q[k]for q in observed)
                    cells.append(dict(seed=i,mode=m,family=f,early=e,halt=stop,n=24,opening=count("opening"),
                          decision=sum(go),quiet=count("wait"),next=sum(q["after"]==0 for q in observed),
                          recall=count("name"),full=sum(success),other=sum(q["choice"]>=2 for q in observed)))
                levels.append([int(all(v))for v in zip(*sides,strict=True)])
            index[m,f]=levels
            a,b=levels
            report=dict(seed=i,mode=m,family=f,last=sum(a),first=sum(b),
                  both=sum(all(v)for v in zip(a,b,strict=True)),
                  complete=sum(all(v)for v in zip(*visits,strict=True)),
                  failed=sum(r["halt"]*(1-r["wait"])for e in (0,1)for r in parts[m,f,e,1]))
            rows.append(report)
    return rows,cells,index


def total(t):
    runs=t["runs"]
    data={k:buckets(t[k],"seed")for k in RAW[1:]}
    result=[];gates=[];pairs=[];stories=[];harm=[];orders=[];cells=[]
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
        task=transfer(z["turns"],i)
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
        track,lessons,index=contrast(i,z["opposed"])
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
            for ref in ("direct","recent","balanced","recentmix","balancedmix_cut"):
                if ref==m:continue
                prior0=stream(ref,"items")
                assert all(q0["case"]==q1["case"]and q0["observation"]==q1["observation"]and q0["memory"]==q1["memory"]
                    for q0,q1 in zip(original,prior0,strict=True))
                def metric(label):
                    def query(x):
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
                for k in ("quartet","first","last","mixed","qualified","prior","use","unsafe"):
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
            teaching=mix=0
            if m=="balanced":
                delta=against("recent")
                teaching=int(delta["quartet_net"]>=12 and delta["first_net"]>=10 and
                             delta["last_lost"]<=2 and delta["mixed_net"]>=-2)
            if m=="balancedmix":
                delta=against("balanced")
                mix=int(delta["quartet_net"]>=8 and delta["mixed_net"]>=8 and
                        against("balancedmix_cut")["quartet_net"]>=6 and
                        not delta["unsafe_gain"]and delta["prior_lost"]<=2)
            gates.append(dict(seed=i,mode=m,quartets=both,worst=enough,full=sum(r["complete"]for r in contrast0),
                  earlier=sum(present(m,1)),later=sum(present(m,0)),mixing=count("groups"),routes=count("ordered"),
                  selected=count("selected"),sense=count("scope"),correct=count("complete"),opposite=count("opposite"),
                  use=count("use"),prior=count("prior"),withdrawals=explicit,opening=begin,reply=speak,follow=follow,
                  unsafe=sum(contacts(m)),new=new,clear=safe,absolute=passed,teaching=teaching,extra=mix,
                  eligible=passed*int(teaching or mix)))
    return dict(summary=result,stories=stories,reversals=orders,cells=cells,harm=harm,gates=gates)


def verify():
    t=total({k:list(rows(k,"helmsman"))for k in RAW})
    for k,v in t.items():assert list(rows(k,"helmsman"))==v,k
    for r in t["gates"]:print("HELMSMAN",*r.values())


if __name__=="__main__":verify()
