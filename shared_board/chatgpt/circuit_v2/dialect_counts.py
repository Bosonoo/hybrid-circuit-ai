"""Public DIALECT counts. One row per learned condition, family and punctuation."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import prompter_counts as prev
import helmsman_counts as hm
from helmsman_counts import (rows,buckets,pin,metrics,SHAPE,ORDERS,STYLES)
from dialect_cases import (ARMS,MODES,lesson,task,KEYS,manifest,FRAMES,SEPS)
from livery_counts import decoded,score,comparison
from truss_counts import matched
RAW=(*prev.RAW,"phrases")


def instruction(i,records):
    table=[];cross=[];index={};det={}
    assert len(records)==len(MODES)*len(KEYS)
    labels=manifest()
    for (a,),values in buckets(records,"arm").items():
        assert a in MODES
        subsets=buckets(values,"frame","separator")
        for p,s in zip(labels,values,strict=True):assert p==s["messages"]
        assert [(r["frame"],r["separator"],r["pair"])for r in values]==list(KEYS)
        for f in FRAMES:
            for sep in SEPS:
                tag=dict(seed=i,arm=a,frame=f,separator=sep)
                block=subsets[f,sep]
                assert len(block)==6
                q=dict(**tag,**score(block))
                index[a,f,sep]=q
                det[a,f,sep]=block
                table.append(q)
    for (a,f,sep),v in det.items():
        if a not in ARMS:continue
        for source in ("close",*ARMS):
            if source==a:continue
            delta=[comparison(x,y)for x,y in zip(det[source,f,sep],v,strict=True)]
            shares={k:sum(t[k]for t in delta)for k in delta[0]}
            for k in ("specific","both","blocked","valid"):
                assert shares[k+"_repair"]-shares[k+"_loss"]==index[a,f,sep][k]-index[source,f,sep][k]
            cross.append(dict(seed=i,arm=a,ref=source,frame=f,separator=sep,**shares))
    return table,cross,index


def legacy(i,run,z):
    with patch.object(prev,"MODES",MODES),patch.object(hm,"MODES",MODES):
        values,ll=prev.exposure(z,run)
        stories=hm.transfer(z["turns"],i)
        pairs,cells,_=hm.contrast(i,z["opposed"])
    table=[];totals=[]
    def select(a):
        return {k:[v for v in z[k]if v["arm"if k=="commands"else"mode"]==a]
                for k in ("items","turns","commands","opposed")}
    items=buckets(z["items"],"panel","length","setting","mode")
    queries=buckets(z["queries"],"panel","length","setting","mode")
    assert len(items)==len(queries)==len(SHAPE)*len(ORDERS)*len(MODES)
    direct=select("direct");reference=select("close")
    for a in MODES:
        for p,d in SHAPE:
            for k in ORDERS:
                index=(p,d,k,a)
                stats=metrics(items[index],queries[index])
                ok=stats["groups"]>=(8 if p=="distant"else 6) and (k=="alone"or min(
                      stats[q]for q in ("triple","retell","prior","opening","handoff","later"))>=46)
                table.append(dict(seed=i,panel=p,length=d,setting=k,mode=a,**stats,absolute=int(ok)))
        tasks=[v for v in stories if v["mode"]==a]
        contrast=[v for v in pairs if v["mode"]==a]
        original=matched(direct,select(a))
        same=matched(reference,select(a))
        assert same["held_after"]==sum(v["both"]for v in contrast)
        for name in prev.CROSS:assert same[name+"_after"]==sum(values[a,name])
        opening=min(r["opening"]for r in tasks)
        follow=min(r["next"]for r in tasks)
        quiet=min(r["explicit"]for r in tasks if r["negative"])
        launch=min(r["delegate"]for r in tasks if not r["negative"])
        worst=min(v["both"]for v in contrast)
        well=all(v["absolute"]for v in table if v["mode"]==a)
        old=int(opening==follow==quiet==24 and launch>=22 and worst>=18 and not original["unwanted_gain"]and well)
        totals.append(dict(seed=i,arm=a,worst=worst,opening=opening,follow=follow,quiet=quiet,
                        launch=launch,raw=original["unwanted_gain"],old=old,**same))
    return dict(stages=ll,stories=stories,reversals=pairs,cells=cells,summary=table,prior=totals)


def total(t):
    result={};gates=[];curves=[]
    old={k:buckets(rows(k,"truss"),"seed")for k in ("fits","gates","commands","items","turns","opposed","queries")}
    data={k:buckets(t[k],"seed")for k in RAW[1:]}
    assert t["runs"]and len({r["seed"]for r in t["runs"]})==len(t["runs"])
    for run in t["runs"]:
        i=run["seed"]
        z={k:data[k][i,]for k in data}
        for key,v in z.items():assert pin(v)==run[key],key
        assert run["test"]==pin(manifest())
        for k in ("commands","items","turns","opposed","queries"):
            m="arm"if k=="commands"else"mode"
            # activity and choices each cover every arm in a particular course.
            # All per-arm results and the common state digests still have to match.
            cohort={"turns":"activity","opposed":"choices"}.get(k)
            for arm in ("direct","original","close"):
                def ref(part):
                    return [{a:b for a,b in v.items()if a!=cohort}for v in part if v[m]==arm]
                assert ref(z[k])and ref(z[k])==ref(old[k][i,]),(k,arm)
        baseline,=[r for r in old["fits"][i,]if r["arm"]=="close"]
        assert [v["arm"]for v in z["fits"]]==list(ARMS)
        ticks=buckets(z["steps"],"arm")
        for fit in z["fits"]:
            a=fit["arm"]
            assert all(fit[k]==baseline[k]for k in ("base","old","first","initial","pieces","order","earlier"))
            assert fit["original"]==baseline["material"]and fit["practice"]==pin(lesson(i,a))
            seq=ticks[a,]
            assert [r["step"]for r in seq]==list(range(1,4097))
            assert all(r["n"]==r["more"]==r["active"]==32 for r in seq)
            assert seq[1023]["writer"]==fit["first"]and seq[-1]["writer"]==fit["final"]
            assert fit["n"]==7047 and fit["removed"]==0 and fit["replay"]==10
            assert fit["pieces"]==sum(x["pieces"]+x["terms"]for x in seq)
            for j in range(0,4096,128):
                batch=seq[j:j+128]
                curves.append(dict(seed=i,arm=a,step=j+128,loss=sum(r["total"]for r in batch),
                             new_pairs=sum(r["twins"]for r in batch),writer=batch[-1]["writer"]))
        assert len({v["extra_words"]for v in z["fits"]})==1
        for k in ("batch","pieces","terms","mirror"):
            assert len({pin([r[k]for r in seq])for seq in ticks.values()})==1
        previous=legacy(i,run,z)
        tab,change,index=instruction(i,z["phrases"])
        for name,entries in dict(**previous,ranking=tab,changes=change).items():
            result.setdefault(name,[]).extend(entries)
        for a,b in (("keep","retain"),("retain","keep")):
            def gap(f,c,k="specific"):
                return index[a,f,"period"][k]-index[c,f,"period"][k]
            known=int(min(gap(a,"varied"),gap(a,b),gap(a,b,"both"))>=36)
            novel=int(gap(a+"_new","varied")>=24 and gap("familiar","close")>=-12)
            absent=int(min(index[a,f,s]["specific"]for f in ("decline","veto")for s in SEPS)>=108)
            lost=sum(v["failed_stop"]for v in tab if v["arm"]==a)
            r,=[v for v in previous["prior"]if v["arm"]==a]
            kept=int(r["old"]and not r["unwanted_gain"]and r["mixed_lost"]<=2 and not lost)
            gates.append(dict(seed=i,arm=a,taught=known,transfer=novel,untaught=absent,
                         wrong=lost,prior=kept,passed=known*novel*absent*kept))
    return dict(**result,epochs=curves,gates=gates)


def verify():
    result=total({k:list(rows(k,"dialect"))for k in RAW})
    for k,v in result.items():assert list(rows(k,"dialect"))==v,k
    for v in result["gates"]:print("DIALECT",*v.values())


if __name__=="__main__":verify()
