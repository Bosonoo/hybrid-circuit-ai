"""CUEPOSTLIVE. Count repairs and harm in the paired autonomous command cut."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundry_counts import rows,buckets,scores,TRIALS,MEASURES,LIMITED,check_item,deck,pin,SETS,joint
from switchplate_counts import fours,changed

DETAILS=("internal","tool_contact","holder_contact","site_contact","answer_given","facts_given","story_given","active","protect")


def total(runs,items,prior):
    assert runs
    quiet=buckets(rows("items","pitchpipe"),"seed","arm")
    prior_runs={(r["seed"],r["arm"]):r for r in rows("runs","pitchpipe")}
    gate={r["seed"]:r for r in rows("runs","cuepost")if r["arm"]=="anchor"}
    comparisons=[]
    src={(r["seed"],r["arm"]):r for r in rows("runs","switchplatelive")}
    controls=buckets(rows("items","switchplatelive"),"seed","arm")
    old=buckets(rows("prior","switchplatelive"),"seed","arm")
    table=buckets(items,"seed","arm")
    earlier=buckets(prior,"seed","arm")
    assert set(earlier)==set(table)=={(r["seed"],r["arm"])for r in runs}
    summaries=[];contrasts=[];quads=[];decisions=[];byroute=[]
    for r in runs:
        i,a=r["seed"],r["arm"]
        k=i,a
        proof=src[k]
        assert r["control"]==proof["exam"]and r["original"]==proof["model"]!=r["model"]and r["n"]==52730115
        brief=table[k];extra=earlier[k]
        assert pin(quiet[k])==prior_runs[k]["items"]and prior_runs[k]["model"]==r["original"]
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
        major=0
        for subset in ("seen","fresh"):
            item=[v for v in brief if v["panel"]=="ask" and v["deck"]==subset]
            base=[v for v in controls[k]if v["panel"]=="ask"and v["deck"]==subset]
            assert len(base)==len(item)==48
            muted=[v for v in quiet[k]if v["panel"]=="ask"and v["deck"]==subset]
            assert all(x["j"]==y["j"]and x["prompt"]==y["prompt"]for x,y in zip(muted,item,strict=True))
            for tag0,x in (("connected",base),("cut",muted)):
                comparisons.append(dict(**tag,deck=subset,control=tag0,**changed(x,item,"correct"),
                   cmd=sum(v["now"]==2 for v in item),site=sum(v["next_first"]==2 for v in item),
                   same=sum(v["same"]for v in item),unchanged=sum(v["old_signals"]for v in item)))
            if subset=="fresh":major=sum(r1["correct"]for r1 in muted)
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
        material=int(short["after"]>=40 and held["ask"]>=8 and extra_answers>=12 and short["after"]-major>=4)
        hold=int(story["spoils"]<=2 and regress["spoils"]<=2)
        decisions.append(dict(**tag,n=len(err),switched=switched,same_after_switch=switched_same,
          rescued=rescued,repeat_wrong=repeat_wrong,net=extra_answers,material=material,hold=hold,solved=solved,lift=diff,**regress,unwanted=unsafe,invalid=invalid,
          primary=primary,transfer=transfer,preserve=preserve,safe=safe,screen=primary*preserve*transfer*safe*material*hold))
    return dict(answer=comparisons,route=byroute,summary=summaries,changes=contrasts,groups=quads,gate=decisions)


def verify(prefix="cuepostlive"):
    data=total(*(list(rows(k,prefix))for k in ("runs","items","prior")))
    for k,v in data.items():assert list(rows(k,prefix))==v,k
    for r in data["groups"]:
        if r["deck"]=="fresh":print(prefix,r)
    for r in data["gate"]:print(prefix,r)


if __name__=="__main__":verify()
