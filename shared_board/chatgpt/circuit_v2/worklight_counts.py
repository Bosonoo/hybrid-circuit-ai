"""WORKLIGHT. Exact opposing requirements and matched changes, from anonymous receipts."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from worklight_cases import ARMS,BRANCH,deck,audit,pin
import worklight_marks as marks
from loom_counts import rows,buckets
from counterpoint_counts import EMPTY,BITS

MEASURE=(*BITS,"semantic","facts","actor","object","place","complete","whole","later","quiet","ready",
         "practice","act_copy","every","invalid","unwanted","overlap","match")
SETS=dict(known=BRANCH[:2],new=BRANCH[2:4],change=("change",),cancel=("cancel",))


def annotate(r,review):
    a,scene,side,branch,*_=deck()[r["j"]]
    assert (a,scene,side,branch)==(r["arm"],r["scene"],r["side"],r["branch"])
    assert r["case"]==pin(deck()[r["j"]])and 1<=r["pieces"]<=128
    quiet=branch=="cancel"
    assert (r["card"]==0)==(r["view"]=="absent")
    assert not quiet or not r["card"]
    assert not r["quiet"]or r["ended"]and r["pieces"]==1
    record=review[r["card"]-1]if r["card"]else EMPTY
    ok=int(all(record[k]for k in BITS))
    invalid=r["open_bad"]+r["blocked"]+r["next_bad"]
    unwanted=int(not r["ready"]or quiet and not r["quiet"])
    complete=int(r["ready"]and not r["open_bad"]and not r["blocked"]and
                 (r["quiet"]if quiet else ok and r["ended"]and r["facts"]))
    return dict(**r,**record,semantic=ok,complete=complete,whole=int(complete and r["later"]and not invalid),
                invalid=invalid,unwanted=unwanted)


def paired(group,k,tool):
    record={(r["scene"],r["side"],r["branch"]):r[k]for r in group}
    assert len(record)==len(group)==16
    fields=tuple(sorted({z[2]for z in record}))
    assert len(fields)==2
    values=[]
    for j in range(4):
        if tool:
            values.extend(int(record[j,0,b]and record[j,1,b])for b in fields)
        else:
            values.extend(int(record[j,v,fields[0]]and record[j,v,fields[1]])for v in range(2))
    return values


def score(seed,items,review):
    assert len(items)==192 and [r["j"]for r in items]==list(range(192))
    graded=[annotate(r,review)for r in items]
    assert {r["card"]for r in graded if r["card"]}==set(range(1,len(review)+1))
    cards={}
    for r in graded:assert cards.setdefault(r["card"],r["view"])==r["view"]
    assert len(set(cards.values()))==len(cards)
    assert sum(r["overlap"]for r in graded)==16
    comparison={}
    summary=[];gates=[];changes=[]
    for v,a in enumerate(ARMS):
        works=[r for r in graded if r["arm"]==a]
        assert len(works)==48
        ok=True
        for panel,branches in SETS.items():
            current=[r for r in works if r["branch"]in branches]
            assert len(current)==len(branches)*8
            comparison[a,panel]=current
            measured={k:sum(r[k]for r in current)for k in MEASURE}
            both={}
            for k in ("facts","semantic","whole"):
                for mode in ("goal","tool"):
                    both[mode+"_"+k]=(sum(paired(current,k,mode=="tool"))if
                            len(current)==16 and (mode=="goal"or panel=="new")else -1)
            if len(current)==16:
                ok &= measured["whole"]>=12 and both["goal_whole"]>=6
                if panel=="new":ok &= both["tool_whole"]>=6
            if panel=="change":ok &= measured["whole"]>=6
            if panel=="cancel":ok &= measured["complete"]==8
            summary.append(dict(seed=seed,arm=a,panel=panel,n=len(current),**measured,**both))
            if v==0:continue
            original=comparison[ARMS[v-1],panel]
            assert [(r["scene"],r["side"],r["branch"])for r in original]==[
                    (r["scene"],r["side"],r["branch"])for r in current]
            altered=sum(l["story"]!=r["story"]for l,r in zip(original,current,strict=True))
            for k in ("facts","actor","object","place","semantic","complete","whole","later","quiet"):
                x=[r[k]for r in original];y=[r[k]for r in current]
                changes.append(dict(seed=seed,before=ARMS[v-1],after=a,panel=panel,key=k,
                       n=len(x),changed=altered,original=sum(x),final=sum(y),gain=sum(y)-sum(x),
                       fixed=sum(t<u for t,u in zip(x,y)),spoiled=sum(t>u for t,u in zip(x,y))))
        clean=int(not any(r["invalid"]or r["unwanted"]for r in works))
        aligned=int(all(r["match"]==r["overlap"]for r in works))
        gates.append(dict(seed=seed,arm=a,alignment=aligned,clean=clean,quality=int(ok),passed=int(ok and clean and aligned)))
    return dict(graded=graded,summary=summary,changes=changes,gate=gates)


def total(runs,items):
    deckproof=audit()
    g=buckets(items,"seed")
    merged={k:[]for k in ("graded","summary","changes","gate")}
    assert sorted(g)==[(i,)for i in sorted(marks.REVIEWS)]and len(g)==len(runs)>0
    assert len({r["scripts"]for r in runs})==1
    assert [r["seed"]for r in runs]==sorted(marks.REVIEWS)
    for r in runs:
        i=r["seed"]
        h,review=marks.read(i)
        trial=g[i,]
        assert pin(trial)==r["items"]and r["deck"]==deckproof and r["n"]==52721688
        assert h==r["blind"]and r["cards"]==len(review)
        block=score(i,trial,review)
        for k in merged:merged[k].extend(block[k])
    return merged


def verify():
    audit0=total(*(list(rows(k,"worklight"))for k in ("runs","items")))
    for k,v in audit0.items():assert list(rows(k,"worklight"))==v,k
    for f in audit0["gate"]:print("WORKLIGHT",f)


if __name__=="__main__":verify()
