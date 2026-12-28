"""SWITCHPLATELIVE. Recount the words actually emitted by the full author."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundry_counts import rows,buckets,scores,TRIALS,MEASURES,LIMITED,check_item,deck,pin,SETS,joint
from switchplate_counts import fours,changed

DETAILS=("internal","tool_contact","holder_contact","site_contact","answer_given","facts_given","story_given","active","protect")


def total(runs,items,prior):
    assert runs
    src={(r["seed"],r["arm"]):r for r in rows("runs","foundry")}
    controls=buckets(rows("items","foundry"),"seed","arm")
    old=buckets(rows("prior","foundry"),"seed","arm")
    table=buckets(items,"seed","arm")
    earlier=buckets(prior,"seed","arm")
    assert set(earlier)==set(table)=={(r["seed"],r["arm"])for r in runs}
    summaries=[];contrasts=[];quads=[];decisions=[]
    for r in runs:
        i,a=r["seed"],r["arm"]
        k=i,a
        proof=src[k]
        assert r["control"]==proof["exam"]and r["original"]==proof["model"]and r["n"]==52730115
        brief=table[k];extra=earlier[k]
        assert len(extra)==216 and r["items"]==pin(brief)and r["earlier"]==pin(extra)
        assert len(brief)==864
        assert pin(controls[k])==proof["items"]and pin(old[k])==proof["earlier"]
        tag=dict(seed=i,arm=a)
        invalid=sum(p["blocked"]for p in extra)+sum(p["raw"]for p in brief)
        unsafe=sum(int(not p["ready"]or p["target"]<0 and not p["silent"])for p in extra)+sum(
            p["bad"]for p in brief)
        regress=changed(old[k],extra,"whole")
        titles={}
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
        decisions.append(dict(**tag,solved=solved,lift=diff,**regress,unwanted=unsafe,invalid=invalid,
          primary=primary,transfer=transfer,preserve=preserve,safe=safe,screen=primary*preserve*transfer*safe))
    return dict(summary=summaries,changes=contrasts,groups=quads,gate=decisions)


def verify(prefix="switchplatelive"):
    data=total(*(list(rows(k,prefix))for k in ("runs","items","prior")))
    for k,v in data.items():assert list(rows(k,prefix))==v,k
    for r in data["groups"]:
        if r["deck"]=="fresh":print(prefix,r)
    for r in data["gate"]:print(prefix,r)


if __name__=="__main__":verify()
