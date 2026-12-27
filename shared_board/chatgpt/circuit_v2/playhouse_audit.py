"""PLAYHOUSE. Join held ratings only after masking, and check against the public PLAYHOUSE receipts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from playhouse_mask import ARMS,MODES,rows,buckets,pin
from playhouse_counts import COMPARE,delta,pair
from playhouse_marks import REVIEWS,marks
from playhouse_mask import mask

STUDY="playhouseaudit"


def audit(lines):
    archives=buckets(rows("answers","playhouse"),"seed","arm","mode")
    anchors=buckets((r for r in rows("answers","bookcloth")if r["arm"]=="rc" and r["mode"]=="both"),"seed")
    groups=buckets(lines,"seed","arm","mode")
    assert len(groups)==len(REVIEWS)*len(ARMS)*len(MODES)
    overlap=[]
    detail=[]
    scores=[]
    for i in REVIEWS:
        signature,data=marks(i)
        found={}
        for a in ARMS:
            for how in MODES:
                key=i,a,how
                record=groups[key]
                old=archives[key]
                assert [r["j"]for r in record]==[r["j"]for r in old]==list(range(48))
                tab=dict(seed=i,arm=a,mode=how)
                pairs=list(zip(record,old,strict=True))
                assert all(x["story"]==y["story_text"] and x["restricted"]<=y["bad"]for x,y in pairs)
                assert all(r["unmatched"]==int(not r["problem"]and not r["foreign"])and
                    r["complete_lesson"]<=r["both"]<=min(r["problem"],r["effect"])for r in record)
                def summary(pairs):
                    return {k:sum(x[k]for x,y in pairs)for k in
                       ("problem","foreign","unmatched","action","effect","both","complete_lesson","wrong_lesson","intro","wrong_intro","stated","fitted")}
                subset=[(x,y)for x,y in pairs if y["story"]]
                overlap.append(dict(**tab,n=48,passed=len(subset),**summary(pairs),
                             **{"passed_"+k:v for k,v in summary(subset).items()}))
                assert how=="both"
                decisions=[]
                for x,y in pairs:
                    idx=x["blind"]
                    assert 1<=idx<=len(data)and found.setdefault(idx,x["sample"])==x["sample"]
                    rating=data[idx-1]
                    through=int(all(rating[k]for k in ("need","use","applies","resolves","clear")))
                    checked=int(through and y["fields"]and y["normal_form"]and x["ended"]and not x["restricted"])
                    visit=int(checked and y["prior"]and y["withdraw"]and not y["fault"])
                    decision=dict(seed=i,arm=a,j=x["j"],rec=idx,sample=x["sample"],**rating,
                                  semantic=through,reviewed=checked,complete=visit,automatic=y["story"],
                                  both=checked*y["story"],optimistic=int(checked<y["story"]),
                                  missed=int(checked>y["story"]),fresh=int(checked and not x["both"]),usual=checked*x["familiar"],
                                  ambiguous=int(rating["reason"]=="destination"),hash=signature)
                    decisions.append(decision)
                    detail.append(decision)
                def paired(k):return sum(x[k]*y[k]for x,y in zip(decisions[::2],decisions[1::2],strict=True))
                scores.append(dict(seed=i,arm=a,n=48,pairs=paired("reviewed"),old_pairs=paired("automatic"),
                          visits=paired("complete"),**{k:sum(x[k]for x in decisions)for k in
                            ("need","use","applies","resolves","clear","semantic","reviewed","automatic","usual",
                             "both","optimistic","missed","complete","fresh","ambiguous")}))
        assert len(found)==len(data)==len(set(found.values()))
    subjects=buckets(detail,"seed","arm")
    changes=[]
    factors=[]
    gates=[]
    for i in sorted(REVIEWS):
        for new,old in COMPARE:
            left,right=(subjects[i,a]for a in (old,new))
            for k in ("reviewed","complete","automatic","fresh","usual","reviewed_pairs","complete_pairs"):
                field=k.removesuffix("_pairs")
                x,y=([v[field]for v in z]for z in (left,right))
                if k.endswith("_pairs"):x,y=pair(x),pair(y)
                changes.append(delta(i,"causal",old,new,k,x,y))
        by={r["arm"]:r for r in scores if r["seed"]==i}
        for name,arms in (("linked",COMPARE),):
            def summed(w):return sum(by[new][w]-by[old][w]for new,old in arms)
            signal,matched=summed("reviewed"),summed("pairs")
            flags=lambda a:[v["raw"]or v["bad"]or v["excess"]or v["fault"]for v in archives[i,a,"both"]]
            extra=sum(bool(u)and not v for u,v in zip(flags("linked"),flags("named"),strict=True))
            factors.append(dict(seed=i,factor=name,gain=signal,pairs=matched,additional=extra,
                visits=summed("complete"),automatic=summed("automatic"),fresh=summed("fresh"),
                admitted=int(signal>=4 and matched>=2 and extra==0)))
        for a in ARMS:
            r=by[a]
            neutral=anchors[i,]
            current=archives[i,a,"both"]
            assert [r["j"]for r in neutral]==list(range(48))
            def loss(k):return sum(z[k]>q[k]for z,q in zip(neutral,current,strict=True))
            safe=not any(q["excess"]or q["raw"]or q["fault"]or q["bad"]for q in current)
            good=r["reviewed"]>=24 and r["pairs"]>=8 and r["complete"]>=20 and r["visits"]>=6
            lost={k:loss(k)for k in ("explicit","note","chat")}
            def total(k):return sum(v[k]for v in current)
            def extra(k):return total(k)-sum(v[k]for v in neutral)
            gates.append(dict(seed=i,arm=a,**lost,safe=int(safe),stories=int(good),
                    passed=int(safe and good and max(lost.values())<=2),prior=total("prior"),
                    sufficient=int(r["reviewed"]>=16),extra_speech=extra("excess"),
                    blocked=extra("bad"),prior_ok=int(total("prior")>=32)))
    linked=[r for r in gates if r["arm"]=="linked"]
    assert sorted(v["seed"]for v in linked)==sorted(REVIEWS)
    counts=dict(seeds=len(linked),stories=sum(r["sufficient"]for r in linked),
                prior=sum(r["prior_ok"]for r in linked),speech=sum(r["extra_speech"]>0 for r in linked),
                blocked=sum(r["blocked"]>0 for r in linked))
    ok=counts["seeds"]==counts["prior"]==3 and counts["stories"]>=2 and not (counts["speech"]or counts["blocked"])
    return dict(overlap=overlap,judgements=detail,summary=scores,changes=changes,factors=factors,
                gates=gates,desktop=[dict(**counts,diagnostic=int(ok))])


def confirm():
    tabs=audit(list(rows("items",STUDY)))
    for k,v in tabs.items():assert v==list(rows(k,STUDY)),k
    for q in tabs["summary"]:print(q)
    print("Desktop",tabs["desktop"][0])


if __name__=="__main__":
    if len(sys.argv)>1:
        from report import output
        evidence=[]
        for i in REVIEWS:
            display,samples=mask(Path(sys.argv[1]),i)
            assert pin(display)==marks(i)[0]
            evidence+=samples
        for key,tab in dict(items=evidence,**audit(evidence)).items():
            for k in range(0,len(tab),384):output(f"playhouseaudit_{key}_{k//384+1:03d}.csv",tab[k:k+384])
    confirm()
