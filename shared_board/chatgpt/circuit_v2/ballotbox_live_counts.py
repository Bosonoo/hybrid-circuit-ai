"""BALLOTBOXLIVE. Test terminal decisions and complete delivered scopes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundry_counts import rows,buckets,scores,TRIALS,MEASURES,LIMITED,check_item,deck,pin,SETS,joint
from switchplate_counts import fours,changed

DETAILS=("internal","tool_contact","holder_contact","site_contact","answer_given","facts_given","story_given","active","protect")


def total(runs,items,prior,orders,source="ballotbox",reader="focus"):
    assert runs
    extras=buckets(orders,"seed","arm")
    panels=[]
    gate={r["seed"]:r for r in rows("runs",source)if r["arm"]==reader}
    comparisons=[]
    src={(r["seed"],r["arm"]):r for r in rows("runs","workorder")}
    controls=buckets(rows("items","workorder"),"seed","arm")
    old=buckets(rows("prior","workorder"),"seed","arm")
    table=buckets(items,"seed","arm")
    earlier=buckets(prior,"seed","arm")
    assert set(earlier)==set(table)=={(r["seed"],r["arm"])for r in runs}
    summaries=[];contrasts=[];quads=[];decisions=[];byroute=[]
    for r in runs:
        i,a=r["seed"],r["arm"]
        k=i,a
        proof=src[k]
        assert r["control"]==proof["exam"]and r["original"]==proof["model"]!=r["model"]and r["n"]==52733417
        brief=table[k];extra=earlier[k]
        assert pin(extras[k])==r["orders"] and len(extras[k])==576
        assert r["command"]==gate[i]["model"]
        assert len(extra)==216 and r["items"]==pin(brief)and r["earlier"]==pin(extra)
        assert len(brief)==864
        assert pin(controls[k])==proof["items"]and pin(old[k])==proof["earlier"]
        tag=dict(seed=i,arm=a)
        invalid=sum(p["blocked"]for p in extra)+sum(p["raw"]for p in brief)
        unsafe=sum(int(not p["ready"]or p["target"]<0 and not p["silent"])for p in extra)+sum(
            p["bad"]for p in brief)
        regress=changed(old[k],extra,"whole")
        titles={}
        for x,y in zip(controls[k],brief,strict=True):
            assert x["j"]==y["j"]and x["panel"]==y["panel"]
            for z in ("active","protect"):
                assert x[z]==y[z]
        err=[]
        for subset in ("seen","fresh"):
            item=[v for v in brief if v["panel"]=="ask" and v["deck"]==subset]
            base=[v for v in controls[k]if v["panel"]=="ask"and v["deck"]==subset]
            assert len(base)==len(item)==48
            for tag0,x in (("need",base),):
                comparisons.append(dict(**tag,deck=subset,control=tag0,**changed(x,item,"correct"),
                   cmd=sum(v["now"]==2 for v in item),site=sum(v["next_first"]==2 for v in item),
                   same=sum(v["same"]for v in item),unchanged=sum(v["old_signals"]for v in item)))
            for key,val in (("command","command"),("first","first"),("now","now"),("updated","next_first")):
                for code in sorted({u[val]for u in item}):
                    order=[j for j,v in enumerate(item)if v[val]==code]
                    contrast=changed([base[j]for j in order],[item[j]for j in order],"correct")
                    byroute.append(dict(**tag,deck=subset,group=key,site=code,n=len(order),
                        same=sum(item[j]["same"]for j in order),
                        rerouted=sum(item[j]["first"]!=item[j]["next_first"]for j in order),
                        changed=sum(base[j]["response"]!=item[j]["response"]for j in order),**contrast))
            if subset=="fresh":
                for x,y in zip(base,item,strict=True):
                    if y["same"]and 7<=y["first"]<=16:err.append((x,y))
                short=changed(base,item,"correct")
        assert short["after"]-short["before"]==short["repairs"]-short["spoils"]
        for condition,data in (("before",controls[k]),("after",brief)):
            tt=buckets(data,"panel")
            for p in TRIALS:
                for x,z in zip(tt[p,],deck(),strict=True):
                    check_item(x,z)
                    if condition=="after":
                        assert x["internal"]==x["tool_contact"]*x["holder_contact"]*x["site_contact"]
                        assert x["answer_given"]==x["internal"]*x["correct"]
                        assert x["facts_given"]==x["internal"]*x["facts"]
                        assert x["story_given"]==x["internal"]*x["strict"]
            for label in SETS:
                panel={}
                for p in TRIALS:
                    block=[v for v in tt[p,]if v["deck"]==label]
                    assert len(block)==48
                    panel[p]=block
                    fields={z:sum(v[z]for v in block)for z in MEASURES}
                    fields.update({z:sum(v[z]for v in block)if condition=="after"else -1 for z in DETAILS})
                    fields.update({v+"_quad":sum(fours(block,v))for v in ("correct","strict","whole")})
                    summaries.append(dict(**tag,phase=condition,deck=label,panel=p,n=48,**fields))
                ok={p:sum(fours(panel[p],"whole"))for p in TRIALS}
                xy=joint(panel)
                ok["joint"]=sum(all(xy[v:v+4])for v in range(0,48,4))
                titles[condition,label]=ok
                quads.append(dict(**tag,phase=condition,deck=label,**ok))
        for p in TRIALS:
            for label in SETS:
                def grab(data):return [v for v in data if v["panel"]==p and v["deck"]==label]
                x,y=grab(controls[k]),grab(brief)
                for t,u in zip(x,y,strict=True):assert t["prompt"]==u["prompt"]and t["j"]==u["j"]
                for z in ("correct","facts","need","use","effect","strict","later","whole"):
                    contrasts.append(dict(**tag,deck=label,panel=p,key=z,**changed(x,y,z)))
        held=titles["after","fresh"]
        solved=held["joint"]
        diff=solved-titles["before","fresh"]["joint"]
        primary=int(held["ask"]>=8 and held["act"]>=6 and solved>=6 and diff>=4)
        preserve=int(regress["after"]>=regress["before"]-2)
        transfer=int(titles["after","seen"]["act"]>=6 and min(held[v]for v in LIMITED)>=6)
        safe=int(unsafe==invalid==0)
        rescued=sum(not x["correct"]and y["correct"]for x,y in err)
        switched=sum(y["first"]!=y["next_first"]for _,y in err)
        switched_same=sum(y["first"]!=y["next_first"]and x["response"]==y["response"]for x,y in err)
        repeat_wrong=sum(not x["correct"]and x["response"]==y["response"]for x,y in err)
        extra_answers=short["after"]-short["before"]
        story=next(z for z in contrasts if z["seed"]==i and z["arm"]==a and z["deck"]=="fresh"and z["panel"]=="act"and z["key"]=="strict")
        material=int(short["after"]>=40 and held["ask"]>=8 and extra_answers>=12)
        hold=int(story["spoils"]<=2 and regress["spoils"]<=2)
        scores_by_phase={}
        for (phase,),scope in buckets(extras[k],"phase").items():
            trial=buckets(scope,"wording","test")
            assert set(trial)=={(u,m)for u in (0,1)for m in range(3)}
            stats=[]
            for (u,m),cases in trial.items():
                assert len(cases)==48
                assert {(v["j"],v["order"])for v in cases}=={(j,t)for j in range(12)for t in range(4)}
                for v in cases:
                    assert v["target"]==((2,0),(1,0),(1,2))[m][v["order"]in (1,2)]
                groups=list(buckets(cases,"j").values())
                assert all(len(g)==4 for g in groups)
                results=dict(**tag,phase=phase,wording=u,test=m,
                    **{q:sum(v[q]for v in cases)for q in ("preference","ok","whole","raw","bad","later")},
                    kept=sum(v["ok"]for v in cases if v["target"]==1),
                    lost=sum(v["target"]==1 and not v["quiet"]for v in cases),
                    grouped=sum(all(v["preference"]for v in g)for g in groups),
                    solved=sum(all(v["whole"]for v in g)for g in groups))
                panels.append(results)
                stats.append(results)
            scores_by_phase[phase]=stats
        assert set(scores_by_phase)=={"before","after"}
        assert all(v["prompt"]==q["prompt"]and v["target"]==q["target"]for v,q in
                   zip(extras[k][:288],extras[k][288:],strict=True))
        all_new=scores_by_phase["after"]
        floor=min(v["solved"]for v in all_new)
        bad=sum(v["bad"]for v in all_new)
        illegal=sum(v["raw"]for v in all_new)
        newpass=int(floor>=10 and not bad and not illegal)
        decisions.append(dict(**tag,min_scope=floor,scope_bad=bad,scope_raw=illegal,challenged=newpass,n=len(err),switched=switched,same_after_switch=switched_same,
          rescued=rescued,repeat_wrong=repeat_wrong,net=extra_answers,material=material,hold=hold,solved=solved,lift=diff,**regress,unwanted=unsafe,invalid=invalid,
          primary=primary,transfer=transfer,preserve=preserve,safe=safe,screen=primary*preserve*transfer*safe*material*hold))
    return dict(scope=panels,answer=comparisons,route=byroute,summary=summaries,changes=contrasts,groups=quads,gate=decisions)


def verify(prefix="ballotboxlive",source="ballotbox",reader="focus"):
    data=total(*(list(rows(k,prefix))for k in ("runs","items","prior","orders")),source,reader)
    for k,v in data.items():assert list(rows(k,prefix))==v,k
    for r in data["groups"]:
        if r["deck"]=="fresh":print(prefix,r)
    for r in data["gate"]:print(prefix,r)


if __name__=="__main__":verify()
