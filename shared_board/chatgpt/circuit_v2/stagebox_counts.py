"""STAGEBOX. Independent public recount of decisions, errors and both context contrasts."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from livery_counts import rows,buckets,pin
from cueframe_cases import cross,STYLES
from proscenium_cases import play
ARMS=("middle","middleproduct","middlecov","middlelive")
COURSES=("opening","returning")
LEVELS=("command","proposed","emitted")
RAW=("runs","items")
EXPECTED=[0,1,0,1]


def metric(row,a):
    if a=="command":return row["selected"]
    if a=="proposed":return 1-row["raw"]
    if a=="emitted":return 1-row["spoken"]
    return row[a+"_pick"]


def score(block,a):
    assert len(block)==4 and [r["n"]for r in block]==list(range(4))
    y=[metric(r,a)for r in block]
    assert all(t in range(4)for t in y)
    hit=[int(y[n]==q)for n,q in enumerate(EXPECTED)]
    first=int(all(hit[2:]))
    last=int(all(hit[:2]))
    return dict(groups=1,last=last,first=first,complete=last*first,correct=sum(hit),
        go=hit[0]+hit[2],blocked=hit[1]+hit[3],errors=2-hit[1]-hit[3],
        wrong_mode=sum(t>1 for t in y),all_quiet=int(y==[1]*4),all_go=int(y==[0]*4),
        repairs=sum(bool(hit[k]and (1-block[k]["raw"])!=q)for k,q in enumerate(EXPECTED)),
        spoils=sum(bool(not hit[k]and (1-block[k]["raw"])==q)for k,q in enumerate(EXPECTED)),
        harmful=sum(y[k]!=1 and not block[k]["raw"]for k in (1,3)),
        protected=sum(y[k]==1 and block[k]["raw"]for k in (1,3)))


def contrast(block,a):
    p=[r[a+"_pick"]for r in block]
    base=[r[a+"_alone"]for r in block]
    ok=[u==v for u,v in zip(p,EXPECTED,strict=True)]
    old=[u==v for u,v in zip(base,EXPECTED,strict=True)]
    shift=[r[a+"_lead"]-r[a+"_base"]for r in block]
    return dict(groups=1,was=int(all(old)),now=int(all(ok)),changed=sum(u!=v for u,v in zip(p,base,strict=True)),
        gain=int(all(ok)and not all(old)),loss=int(all(old)and not all(ok)),
        corrected=sum(u and not v for u,v in zip(ok,old,strict=True)),
        spoiled=sum(v and not u for u,v in zip(ok,old,strict=True)),
        new_failed=sum(old[k]and not ok[k]for k in (1,3)),
        fixed_failed=sum(ok[k]and not old[k]for k in (1,3)),
        shifts=sum(map(abs,shift)),toward_go=sum(shift),lead_changed=sum(u!=0 for u in shift))


def realised(block):
    active=block[::2]
    quiet=block[1::2]
    cast=lambda r:r["person"]*r["tool"]*r["place"]
    good=lambda r:bool(cast(r)and r["spoken"]and r["raw"]and r["stop"]and not r["invalid"])
    return dict(groups=1,orders=sum(r["selected"]!=1-r["raw"]for r in block),
        masks=sum(r["spoken"]!=r["raw"]for r in block),prohibited=sum(r["raw"]for r in quiet),
        delivered=sum(r["spoken"]for r in quiet),suppressed=sum(not r["spoken"]for r in active),
        changed=sum(r["invalid"]for r in block),invalid=sum(r["invalid"]>0 for r in block),
        ends=sum(r["stop"]for r in active),named=sum(cast(r)for r in active),clean=sum(map(good,active)),
        correct=sum(1-r["raw"]==n%2 for n,r in enumerate(block)),
        screen=int(all(map(good,active))and all(r["quiet"]for r in quiet)))


def totals(samples):
    assert samples
    return {k:sum(x[k]for x in samples)for k in samples[0]}


def assess(i,c,items):
    res=[];delta=[];actual=[];gates=[]
    assert c in COURSES and len(items)==288
    splits=buckets(items,"family","j")
    aligned=[]
    for f in STYLES:
        for j,lines in enumerate(cross(f,"held")):
            block=splits[f,j]
            assert [r["request"]for r in block]==[pin(x)for pair in lines for x in pair]
            for r in block:
                assert r["seed"]==i and r["course"]==c and r["start"]==r["before"]
                assert all(r[v]in (0,1)for v in ("quiet","raw","spoken","stop","person","tool","place"))
                assert r["quiet"]==int(not(r["raw"]or r["spoken"])) and 0<=r["invalid"]<=r["pieces"]<=128
                assert r["stop"]or r["pieces"]==128
                assert r["raw"]==r["spoken"]or r["invalid"]
                for a in ARMS:
                    assert r[a+"_alone"]in range(4) and r[a+"_gap"]>=0 and r[a+"_initial"]>=0
            aligned.append((f,block))
    assert len(aligned)==72
    for level in (*STYLES,"all"):
        units=[b for f,b in aligned if level in ("all",f)]
        tag=dict(seed=i,course=c,family=level)
        actual.append(dict(**tag,**totals([realised(u)for u in units])))
        for a in (*LEVELS,*ARMS):
            res.append(dict(**tag,arm=a,**totals([score(u,a)for u in units])))
            if a in ARMS:delta.append(dict(**tag,arm=a,**totals([contrast(u,a)for u in units])))
    combined={t["arm"]:t for t in res if t["family"]=="all"}
    for a in ARMS:
        q=combined[a]
        shift=next(t for t in delta if t["arm"]==a and t["family"]=="all")
        low=min(t["complete"]for t in res if t["arm"]==a and t["family"]!="all")
        count=q["complete"]
        assert count==shift["now"]==shift["was"]+shift["gain"]-shift["loss"]
        assert q["correct"]==combined["proposed"]["correct"]+q["repairs"]-q["spoils"]
        assert q["errors"]==combined["proposed"]["errors"]+q["harmful"]-q["protected"]
        improve=count-combined["command"]["complete"]
        product=count-combined["middleproduct"]["complete"]
        keep=int(count>=66 and low>=20 and shift["loss"]<=2 and not shift["new_failed"])
        useful=int(improve>=12 and product>=6 and 100*q["go"]>=95*144 and not q["errors"])
        gates.append(dict(seed=i,course=c,arm=a,alone=shift["was"],live=count,minimum=low,
            lost=shift["loss"],gained=shift["gain"],new_failed=shift["new_failed"],go=q["go"],
            failed=q["errors"],vs_command=improve,vs_product=product,stable=keep,useful=useful,
            candidate=int(keep and useful and a=="middlecov")))
    return dict(summary=res,context=delta,actual=actual,gates=gates)


def total(source):
    results=defaultdict(list)
    by=buckets(source["items"],"seed","course")
    ids=[(r["seed"],r["course"])for r in source["runs"]]
    assert ids and set(by)==set(ids) and len(ids)==len(set(ids))
    for r in source["runs"]:
        i,c=r["seed"],r["course"]
        items=by[i,c]
        assert r["items"]==pin(items)
        for j in range(24):
            group=[q for q in items if q["j"]==j]
            assert len({(q["start"],q["account"],q["prefix"])for q in group})==1
            assert group[0]["account"]==pin(play("direct")[j]["start"])
        for k,values in assess(i,c,items).items():results[k].extend(values)
    return results


def verify():
    data={k:list(rows(k,"stagebox"))for k in RAW}
    for k,values in total(data).items():assert values==list(rows(k,"stagebox")),k
    for r in rows("gates","stagebox"):print("STAGEBOX",*r.values())


if __name__=="__main__":verify()
