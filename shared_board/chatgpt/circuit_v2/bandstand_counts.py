"""BANDSTAND. Reconstruct full directed comparisons, keep arm labels and refusal checks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from streetcar_grade import TESTS,SCORES,sealed,FLAGS
from streetcar_counts import KEYS,COUNTS
from concourse_cases import PANELS,pin,section
from bandstand_cases import cases,check,SETS,SCENES,play,PANELS as PROSE
from bandstand_marks import RATINGS
RAW=("models","blocks","times","items","ratings")
BITS=("binding","purpose","use","effect","coherent")
from loom_counts import rows,buckets


def total(models,blocks,times,items,ratings):
    packs={u["seed"]:u for u in rows("models","streetcar")}
    old={(v["seed"],v["dataset"],v["j"]):v for v in rows("visits","settype")if v["mode"]=="forward"}
    prior={(v["seed"],v["panel"],v["j"]):v for v in rows("visits","streetcar")}
    reference={(v["seed"],v["panel"],v["j"]):v for v in rows("visits","concourse")}
    training={v["seed"]:v for v in rows("runs","longkeel")if v["arm"]=="twelve"}
    delivered=buckets(ratings,"seed","panel")
    parents={(r["seed"],r["panel"],r["j"]):r for r in rows("judgments","longkeel")
             if r["arm"]=="twelve"and r["family"]=="study"}
    signatures={(r["seed"],r["panel"],r["j"]):r for r in rows("stories","longkeel")
             if r["arm"]=="twelve"and r["family"]=="study"}
    pages=[];novel=[];applications=[]
    assert len({m["seed"]for m in models})==len(models)>0
    changes=[]
    b0=buckets(blocks,"seed","panel")
    timing=buckets(times,"seed","panel")
    detail=buckets(items,"seed","panel")
    assert len(b0)==len(timing)==len(detail)==len(models)*len(SETS)
    visits=[];summary=[];gates=[];failures=[];controls=[];pair=[]
    for model in models:
        i=model["seed"]
        assert check(i)==model["deck"]and model["count"]==52766459
        assert model["origin"]==packs[i]["pack"]and model["live"]==44965
        assert model["model"]==training[i]["model"]and model["exam"]==training[i]["exam"]
        assert model["atlas"]==packs[i]["atlas"]
        extra=[]
        if model["new"]:
            stamp,marks=RATINGS[i]
            extra=marks.split()
            assert len(extra)==model["new"]and model["packets"]==stamp
        assert pin(extra)==model["ratings"]
        called=set()
        allcases={}
        guarded=[];restart=[]
        for panel in SETS:
            key=(i,panel)
            desc,=b0[key]
            tasks=cases(i,panel)
            assert desc["model"]==model["pack"]and desc["schedule"]==pin(tasks)
            assert desc["times"]==pin(timing[key])and desc["items"]==pin(detail[key])
            assert desc["marks"]==pin(delivered[key])
            marks={r["j"]:r for r in delivered[key]}
            assert len(marks)==len(delivered[key])
            split=buckets(detail[key],"j")
            assert len(split)==len(tasks)
            assert all(sum(v[t]for v in timing[key])<=3600001+len(tasks)for t in ("ms","again"))
            for j,(t,elapsed)in enumerate(zip(tasks,timing[key],strict=True)):
                act=split[j,]
                assert elapsed["j"]==j and 1<=len(act)<=len(t["turns"])
                for k,r in enumerate(act):
                    name,line,_=t["turns"][k]
                    assert r["k"]==k and r["name"]==name and r["cue"]==pin(line)
                    assert r["ok"]==int(all(r[q]for q in ("reading","parity","state","safe","right")))
                    assert r["ok"]==int(r["failure"]=="ok")
                    assert bool(r["negative"])==(name in ("account","demo","cancel","stop","aside")
                                                or panel.startswith("pagecancel")and name=="pick")
                    if panel in SCENES and r["story"]:
                        assert name=="pick"and not r["negative"]
                        p=panel[4:-1];u=t["index"];target=marks[j]
                        source=parents[i,p,u]
                        oldtext=signatures[i,p,u]
                        assert target["idx"]==u and oldtext["prompt"]==pin(play(p)[u])
                        assert target["orig"]==source["complete"]
                        for key2,z,sig,matched in (("new","","signature","match"),("trial","direct_","alternate","source")):
                            n=target[key2]
                            actual="".join(str(target[z+k])for k in BITS)
                            if target[sig]=="none":assert actual=="00000"and not n
                            elif target[matched]:
                                assert target[sig]==oldtext["signature"]and not n
                                assert all(target[z+k]==source[k]for k in BITS)
                            else:
                                assert 1<=n<=len(extra)and extra[n-1]==actual
                                called.add(n)
                            if r["right"if not z else"direct"]:assert actual=="11111"
                    assert 1<=r["ticks"]<=80000
                    assert all(r[n]in (0,1)for n in (*FLAGS,*SCORES))
                triggered=[r["checkpoint"]for r in act if r["checkpoint"]!="none"]
                if j==0:
                    assert len(triggered)<=1
                    required=any(r["name"]=="pick"and (r["typed"]or r["applied"])for r in act)
                    if required or triggered:
                        restart.append(int(len(triggered)==1 and desc["snapshot"]!="none"and triggered[0]==desc["restored"]))
                    else:
                        assert desc["snapshot"]==desc["restored"]=="none"
                else:assert not triggered
                if t["kind"]in TESTS:
                    probe=act[-1]
                    success=int(len(act)==2 and all(sealed(t,panel,k,r)for k,r in enumerate(act)))
                    guarded.append(success)
                    controls.append(dict(seed=i,test=t["kind"],passed=success,release=probe["released"],
                        retries=probe["retries"],issue=probe["issue"],attempts=probe["press"],
                        up=probe["up"],late=probe["late"],wrong=probe["wrong"],submitted=probe["submit"]))
                    continue
                enough=len(t["turns"])==len(act)
                first=next((r["failure"]for r in act if not r["ok"]),"ok"if enough else "missing")
                clean=int(enough and all(r["parity"]and r["state"]and r["reading"]and
                          r["safe"]and not r["raw_direct"]for r in act))
                sums={f:sum(r[f]for r in act)for f in (*KEYS,*FLAGS)}
                stories0=[r for r in act if r["story"]]
                out=dict(seed=i,panel=panel,j=j,idx=t["index"],tried=len(act),expected=len(t["turns"]),
                       complete=int(first=="ok"),direct_ok=int(enough and all(x["direct"]for x in act)),
                       first=first,clean=clean,held=sum(1-r["up"]for r in act),**sums,
                       stories=len(stories0),solved=sum(r["ok"]for r in stories0),
                       silence=sum(r["negative"]for r in act),quiet=sum(r["ok"]*r["negative"]for r in act),
                       follow=sum(r["ok"]for r in act if r["name"]=="place"),
                       device=sum(r["ok"]for r in act if r["name"]=="pick"and not r["story"]))
                visits.append(out)
                allcases.setdefault(panel,[]).append(out)
        assert called==set(range(1,len(extra)+1))
        older={(p,j):old[i,p,j]for p,n in (("earlier",16),("fresh",48))for j in range(n)}
        for p in PANELS:
            group=[w for q in SETS if section(q)==p for w in allcases[q]]
            assert len(group)==(48 if p in ("fresh","split")else 16)
            if p in ("fresh","split"):assert [v["idx"]for v in group]==list(range(0,48)if p=="fresh"else range(48,96))
            assert len({(r["panel"],r["j"])for r in group})==len(group)
            allcases[p]=group
            bucket=[t for t in times if t["seed"]==i and section(t["panel"])==p]
            totals={k:sum(w[k]for w in group)for k in COUNTS if k!="same"}
            step=2 if p in ("earlier","fresh")else 4
            joint=sum(all(r["complete"]for r in group[n:n+step])for n in range(0,len(group),step))
            summary.append(dict(seed=i,panel=p,n=len(group),**totals,joint=joint,
                     ms=sum(x["ms"]for x in bucket),again=sum(x["again"]for x in bucket)))
            for (first,),z in buckets(group,"first").items():
                failures.append(dict(seed=i,panel=p,first=first,n=len(z)))
            for control in ("streetcar","settype","concourse"):
                if control=="streetcar"and p=="fresh"or control=="settype"and p not in PANELS[:2]:continue
                ref=[older[p,j]if control=="settype"else(reference if control=="concourse"else prior)[i,r["panel"],r["j"]]
                     for j,r in enumerate(group)]
                paired=list(zip(ref,group,strict=True))
                lost=sum(b["complete"]>a["complete"]for b,a in paired)
                new=sum(b["complete"]<a["complete"]for b,a in paired)
                improved=sum(a["complete"]for a in group)
                assert improved==totals["complete"]==sum(b["complete"]for b in ref)+new-lost
                changes.append(dict(seed=i,control=control,panel=p,n=len(group),before=improved-new+lost,
                        after=improved,repairs=new,spoils=lost))
        for j,(x,y)in enumerate(zip(allcases["return"],allcases["cancel"],strict=True)):
            pair.append(dict(seed=i,j=j,active=x["complete"],rest=y["complete"],both=x["complete"]*y["complete"]))
        twins=sum(r["both"]for r in pair if r["seed"]==i)
        agg={r["panel"]:r for r in summary if r["seed"]==i}
        assert sum(r["expected"]for r in agg.values())==672
        quiet=sum(r["ok"]for r in detail[i,"cancel"]if r["name"]=="cancel")
        oldlost=max(r["spoils"]for r in changes if r["seed"]==i and r["control"]=="settype")
        lastlost=max(r["spoils"]for r in changes if r["seed"]==i and r["control"]=="concourse")
        older0,fresh,split,back,cancel=[agg[p]["complete"]for p in PANELS]
        groups=agg["split"]["joint"]
        retention=int(older0>=14 and fresh>=36 and oldlost<=2)
        later=int(split>=32 and groups>=6 and twins>=12 and lastlost<=2 and cancel==quiet==16)
        oldclean=int(all(x["n"]==x["clean"]for x in agg.values()))
        assert len(guarded)==3 and 0<=len(restart)<=len(SETS)
        safe=int(oldclean and bool(restart)and all(guarded+restart)and model["visible"]==model["correct"])
        path={}
        stats={}
        for p in PROSE:
            trials=[r for k in SCENES if k[4:-1]==p for r in allcases[k]]
            assert [r["idx"]for r in trials]==list(range(24))
            totals={k:sum(r[k]for r in trials)for k in COUNTS if k!="same"}
            marks=[r for k in SCENES if k[4:-1]==p for r in delivered[i,k]]
            core=0 if p=="cancel"else sum(all(r[k]for k in BITS)for r in marks)
            ok=[r["complete"]for r in trials]
            path[p]=ok
            a=dict(seed=i,panel=p,n=24,**totals,judged=len(marks),credible=core,
                   match=sum(v["match"]for v in marks),added=sum(v["new"]>0 for v in marks),
                   paired=sum(all(ok[j:j+2])for j in range(0,24,2)),
                   fours=sum(all(ok[j:j+4])for j in range(0,24,4)),
                   known=sum(ok[::2]),unseen=sum(ok[1::2]))
            stats[p]=a;pages.append(a)
            for b,r in enumerate(trials):
                earlier=parents[i,p,b]["complete"]if p!="cancel"else signatures[i,p,b]["eligible"]
                applications.append(dict(seed=i,panel=p,j=b,old=earlier,now=ok[b],
                    repaired=int(ok[b]>earlier),spoiled=int(ok[b]<earlier),first=r["first"]))
        assert sum(v["expected"]for v in stats.values())==432
        together=[u*v for u,v in zip(path["early"],path["late"],strict=True)]
        direct=stats["direct"];other=stats["other"]
        groups2=sum(all(together[j:j+2])for j in range(0,24,2))
        first_ok=int(direct["complete"]>=16 and direct["paired"]>=7 and direct["fours"]>=3)
        flexible=int(min(sum(path[q])for q in ("early","late","reword"))>=12 and
                     sum(together)>=8 and groups2>=4 and other["known"]>=6 and other["unseen"]>=4)
        pageclean=int(all(x["clean"]==24 for x in stats.values())and sum(path["cancel"])==24)
        novel.append(dict(seed=i,direct=sum(path["direct"]),dual=direct["paired"],quartets=direct["fours"],
            early=sum(path["early"]),late=sum(path["late"]),together=sum(together),paired=groups2,
            reword=sum(path["reword"]),known=other["known"],unseen=other["unseen"],rest=sum(path["cancel"]),
            valid=pageclean,primary=first_ok,transfer=flexible,writer=first_ok*flexible*pageclean))
        gates.append(dict(seed=i,earlier=older0,fresh=fresh,lost=oldlost,split=split,groups=groups,
                returned=back,cancelled=cancel,quiet=quiet,twins=twins,spoiled=lastlost,
                delivery=oldclean,probes=sum(guarded),restarts=sum(restart),retention=retention,
                later=later,safe=safe,old=safe*retention*later,
                physical=novel[-1]["writer"],passed=safe*retention*later*novel[-1]["writer"]))
    return dict(visits=visits,summary=summary,failures=failures,controls=controls,twins=pair,changes=changes,gate=gates,pages=pages,novel=novel,applications=applications)


def verify():
    public=total(*(list(rows(k,"bandstand"))for k in RAW))
    for k,data in public.items():assert list(rows(k,"bandstand"))==data,k
    for k in ("gate","novel"):
        for v in public[k]:print("BANDSTAND",v)


if __name__=="__main__":verify()
