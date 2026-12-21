"""ENDMARK. Locate effects of compulsory and elected page access on actual replies."""
from collections import Counter
from pathlib import Path
from itertools import zip_longest
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinlight as earlier
from twinlight import case,read,digest,readouts,write,ROOT,EVENTS

CATEGORIES=("same","name_only","other_short","changed_first","changed_later","cutoff")
SPLITS=("own","chosen")


def inspect(direct,answer,who):
    for reply in (direct,answer):
        assert reply["reason"] in ("end","limit")
        assert 3 not in reply["ids"]
    lhs=direct["ids"]+([3] if direct["reason"]=="end" else [])
    rhs=answer["ids"]+([3] if answer["reason"]=="end" else [])
    mismatch=next((t for t,(l,r) in enumerate(zip_longest(lhs,rhs)) if l!=r),-1)
    old=bool(who and answer["reason"]=="end" and answer["text"].strip()==who)
    shortened=mismatch>=0 and mismatch<len(rhs) and rhs[mismatch]==3
    if mismatch<0:
        assert answer==direct
        k="same"
    elif answer["reason"]=="limit":
        k="cutoff"
    elif old:
        k="name_only"
    elif shortened:
        k="other_short"
    elif not mismatch:
        k="changed_first"
    else:
        k="changed_later"
    return dict(category=k,first=mismatch,length_before=len(direct["ids"]),length_after=len(answer["ids"]),
                old=int(old),stopped_first=int(shortened and mismatch==0),prefix_stop=int(shortened),
                old_prefix_stop=int(shortened and old),first_piece=int(mismatch==0),
                truncated=int(answer["reason"]=="limit"))


def tally(sub):
    counts=Counter()
    for r in sub:
        counts[r["category"]]+=1
        if r["hurt"]:
            counts["lost_"+r["category"]]+=1
    stat=dict(n=len(sub),**{k:sum(r[k] for r in sub) for k in
            ("direct","correct","fixed","hurt","obsolete","elected","lost_on_prefix","spoiled_correct_name")})
    stat.update({p+k:counts[p+k] for p in ("","lost_") for k in CATEGORIES})
    assert stat["correct"]==stat["direct"]+stat["fixed"]-stat["hurt"]
    assert sum(stat[k] for k in CATEGORIES)==len(sub)
    assert sum(stat["lost_"+k] for k in CATEGORIES)==stat["hurt"]
    return stat


def actor(h,a,i):
    p=h/("v2marginalia"+a+str(i))
    _,_,panels=earlier.inspect(h,a,i,examples=True)
    result=read(p/"result.json")
    totals={(r["method"],r["event"]):r for r in result["totals"]}
    w=read(p/"fit.json")["weights"]["learned"]
    trials=[]
    panels_out=[]
    for panel,org,votes,raw in panels:
        for j,q in enumerate(case.rows(panel)):
            for d in case.DRAWS:
                t=org[str(d)]["opening"][j]
                who=case.origin(case.kind(panel),q,t)
                for ev in EVENTS:
                    z=readouts(panel,d,j,ev,org,votes,raw,w)
                    replies={k:group[j] for k,group in raw[str(d)][ev].items()}
                    for key,field in zip(SPLITS,("light","right"),strict=True):
                        measurement=inspect(replies["direct"],replies[key],who)
                        before,after=z["base"],z[field]
                        lost=int(before and not after)
                        stale=int(ev=="change" and who!=q["new"] and measurement["old"])
                        record=dict(parent=a,seed=i,panel=panel,j=j,draw=d,event=ev,
                               route=key,elected=z["read"],valid=int(bool(who)),direct=before,
                               correct=after,fixed=int(after and not before),hurt=lost,obsolete=stale,
                               lost_on_prefix=lost*measurement["prefix_stop"],
                               spoiled_correct_name=lost*measurement["old"],**measurement,proof=z["proof"])
                        assert not (key=="chosen" and not z["read"] and measurement["category"]!="same")
                        trials.append(record)
    assert len(trials)==672
    for e in EVENTS:
        for key,method in zip(SPLITS,("always","learned"),strict=True):
            rows=[v for v in trials if (v["event"],v["route"])==(e,key)]
            r=totals[method,e]
            assert len(rows)==r["n"]==48
            for name in ("both",*case.FRESH):
                chosen=[v for v in rows if name=="both" or name==v["panel"]]
                counts=tally(chosen)
                if name=="both":
                    for left,right in (("direct","previous"),("correct","result"),("hurt","spoiled"),
                                       ("fixed","fixed"),("obsolete","obsolete")):
                        assert r[right]==counts[left],(a,i,e,key,left,r[right],counts[left])
                panels_out.append(dict(parent=a,seed=i,panel=name,event=e,route=key,**counts,
                                  proof=case.signature(chosen)))
    return trials,panels_out


def emit(h,build=False,verify=False):
    items=[]
    totals=[]
    for a,i in earlier.actors(h):
        rs,groups=actor(h,a,i)
        if build or verify:
            write(ROOT/("metrics/endmark_"+a+str(i)+".csv"),rs,build)
        items.extend(rs)
        totals.extend(groups)
        print(a,i,[(r["event"],r["hurt"],r["lost_name_only"],r["lost_on_prefix"],
             r["lost_changed_first"],r["fixed"]) for r in groups if r["panel"]=="both"
             and r["route"]=="own" and r["event"] in ("natural","change","continue")])
    if build or verify:
        write(ROOT/"metrics/endmark.csv",totals,build)
    print("ENDMARK",len(items),len(totals),case.signature(items),case.signature(totals))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    ops=cli.add_mutually_exclusive_group()
    ops.add_argument("--build",action="store_true")
    ops.add_argument("--verify",action="store_true")
    emit(**vars(cli.parse_args()))
