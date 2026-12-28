"""COXSWAIN. Compare identical visits, with concealed roles and the training head removed."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fairlead_counts import changes,metrics,groups,status,rows,buckets,STEPS,pin,N,SHAPE,ORDERS
from coxswain_cases import MODES,ARMS
from tacet_cases import PANELS,QUIET

RAW=("runs","fits","steps","blocks","queries","items","turns")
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
            repaired,lost=changes([v["complete"]for v in blocks["across",p]],[v["complete"]for v in q])
            def forbidden(a):return [(1-x["wait"])if p in QUIET else 0 for x in a]
            allbad=forbidden(q)
            new,cleared=changes(forbidden(blocks["across",p]),allbad)
            table.append(dict(seed=seed,mode=m,panel=p,negative=int(p in QUIET),**counts,
                unwanted=sum(allbad),extra=new,cleared=cleared,gains=repaired,lost=lost))
    return table


def total(t):
    runs=t["runs"]
    data={k:buckets(t[k],"seed")for k in RAW[1:]}
    result=[];gates=[];pairs=[];stories=[];harm=[]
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
            assert all(r["n"]==32 and r["more"]==32 for r in records)
            assert fit["final"]==records[-1]["writer"]and fit["n"]==7047 and fit["removed"]==147
            assert fit["pieces"]==sum(x["pieces"]+x["terms"]for x in records)
            assert fit["replay"]==10
        for k in ("base","initial","material","order","pieces","practice"):assert len({f[k]for f in z["fits"]})==1
        for k in ("batch","pieces","terms","mirror","clauses"):assert len({pin([x[k]for x in g])for g in steps.values()})==1
        task=transfer(z["turns"],i)
        stories.extend(task)
        q=buckets(z["queries"],"panel","length","setting","mode")
        items=buckets(z["items"],"panel","length","setting","mode")
        assert len(q)==len(items)==len(MODES)*18
        prior={(x["panel"],x["length"],x["setting"]):x for x in rows("summary","fairlead")if x["seed"]==i and x["mode"]=="across"}
        for p,d in SHAPE:
            for k in ORDERS:
                tag=dict(seed=i,panel=p,length=d,setting=k)
                for m in MODES:
                    a=p,d,k,m
                    v=items[a];x=q[a]
                    vals=metrics(v,x)
                    if m=="across":
                        assert all(prior[p,d,k][r]==n for r,n in vals.items())
                    target=8 if p=="distant"else 6
                    ok=vals["groups"]>=target and (k=="alone"or min(vals[z]for z in ("triple","retell","prior"))>=46)
                    result.append(dict(**tag,mode=m,**vals,absolute=int(ok)))
                    for ref in ("across","direct","shuffle","cut"):
                        other="scope_cut"if ref=="cut"else ref
                        if other==m:continue
                        u=items[p,d,k,other]
                        assert all(v1["memory"]==v2["memory"]and v1["case"]==v2["case"]for v1,v2 in zip(u,v,strict=True))
                        stats={}
                        for z1 in ("whole","route","opening","stop","avoid","prior","use","groups","complete","unsafe"):
                            def seq(w,name):
                                t=items[p,d,k,name]
                                if w=="groups":return groups([r["whole"]for r in t])
                                if w=="complete":return [y["complete"]for y in q[p,d,k,name]]
                                if w=="unsafe":return [g for r in t for g in status(r)]
                                return [row[w]for row in t]
                            up,down=changes(seq(z1,other),seq(z1,m))
                            stats.update({z1+"_gain":up,z1+"_lost":down,z1+"_net":up-down})
                        pairs.append(dict(**tag,mode=m,ref=other,**stats))
        for m in MODES:
            test=[z for z in result if z["seed"]==i and z["mode"]==m]
            extra=[z for z in task if z["mode"]==m]
            assert len(test)==18 and len(extra)==10
            passed=[]
            for other in ("across","direct","shuffle"):
                if m==other:continue
                g=[x for x in pairs if x["mode"]==m and x["ref"]==other and x["seed"]==i]
                assert len(g)==18
                gain=lambda name:sum(x[name]for x in g if x["setting"]!="alone")
                delta=gain("groups_net")
                target=gain("complete_net")
                violation=sum(v["unsafe_gain"]for v in g)
                worst=max(v["groups_lost"]for v in g)
                retained=gain("prior_net")>=-2 and gain("use_net")>=-2
                ok=bool(delta>=8 and (other=="across"or target>=80) and worst<=2 and not violation and retained)
                passed.append(ok)
                harm.append(dict(seed=i,mode=m,ref=other,groups=delta,complete=target,earlier=gain("prior_net"),
                        use=gain("use_net"),excess=violation,worst=worst,kept=int(retained),comparison=int(ok)))
            def count(field):return sum(x[field]for x in test if x["setting"]!="alone")
            # Each account occurs in all ten branches. Count the opening once.
            assert len({v["opening"]for v in extra})==1
            permit=min(r["complete"]for r in extra)
            strict=min(r["strict"]for r in extra)
            errors=sum(r["unwanted"]for r in extra)+(24-extra[0]["opening"])
            absolute=int(all(y["absolute"]for y in test))
            safety=int(errors==0 and not sum(y["unsafe"]for y in test))
            gates.append(dict(seed=i,mode=m,groups=count("groups"),ordered=count("ordered"),intent=count("intent"),
                  contact=count("selected"),wanted=count("scope"),qualified=count("complete"),opposite=count("opposite"),
                  handoff=count("use"),prior=count("prior"),unsafe=count("unsafe"),new=permit,earliest=extra[0]["opening"],
                  other=errors,strict=strict,absolute=absolute,clear=safety,
                  advantage=int(m=="scope"and all(passed)),eligible=int(m=="scope"and absolute and safety and
                  permit>=22 and strict>=22 and all(passed))))
    return dict(summary=result,stories=stories,pairs=pairs,harm=harm,gates=gates)


def verify():
    public=total({k:list(rows(k,"coxswain"))for k in RAW})
    for k,v in public.items():assert list(rows(k,"coxswain"))==v,k
    for r in public["gates"]:print("COXSWAIN",*r.values())


if __name__=="__main__":verify()
