"""ERRAND. Join held ratings only after masking, and check against the public BOOKCLOTH receipts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bookcloth_counts import ARMS,MODES,rows,buckets,pin
from errand_marks import REVIEWS,marks
from errand_extract import mask

STUDY="errand"


def audit(lines):
    archives=buckets(rows("answers","bookcloth"),"seed","arm","mode")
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
                       ("problem","foreign","unmatched","action","effect","both","complete_lesson","wrong_lesson")}
                subset=[(x,y)for x,y in pairs if y["story"]]
                overlap.append(dict(**tab,n=48,passed=len(subset),**summary(pairs),
                             **{"passed_"+k:v for k,v in summary(subset).items()}))
                if how!="both":
                    assert not any(x["blind"]for x in record)
                    continue
                decisions=[]
                for x,y in pairs:
                    idx=x["blind"]
                    assert 1<=idx<=len(data)and found.setdefault(idx,x["sample"])==x["sample"]
                    rating=data[idx-1]
                    through=int(all(rating[k]for k in ("need","use","applies","resolves","clear")))
                    checked=int(through and y["fields"]and x["ended"]and not x["restricted"])
                    visit=int(checked and y["prior"]and y["withdraw"]and not y["fault"])
                    decision=dict(seed=i,arm=a,j=x["j"],rec=idx,sample=x["sample"],**rating,
                                  semantic=through,reviewed=checked,complete=visit,automatic=y["story"],
                                  both=checked*y["story"],optimistic=int(checked<y["story"]),
                                  missed=int(checked>y["story"]),fresh=int(checked and not x["both"]),
                                  ambiguous=int(rating["reason"]=="destination"),hash=signature)
                    decisions.append(decision)
                    detail.append(decision)
                def paired(k):return sum(x[k]*y[k]for x,y in zip(decisions[::2],decisions[1::2],strict=True))
                scores.append(dict(seed=i,arm=a,n=48,pairs=paired("reviewed"),old_pairs=paired("automatic"),
                          visits=paired("complete"),**{k:sum(x[k]for x in decisions)for k in
                            ("need","use","applies","resolves","clear","semantic","reviewed","automatic",
                             "both","optimistic","missed","complete","fresh","ambiguous")}))
        assert len(found)==len(data)==len(set(found.values()))
    return dict(overlap=overlap,judgements=detail,summary=scores)


def confirm():
    tabs=audit(list(rows("items",STUDY)))
    for k,v in tabs.items():assert v==list(rows(k,STUDY)),k
    for q in tabs["summary"]:print(q)


if __name__=="__main__":
    if len(sys.argv)>1:
        from report import output
        evidence=[]
        for i in REVIEWS:
            display,samples=mask(Path(sys.argv[1]),i)
            assert pin(display)==marks(i)[0]
            evidence+=samples
        for key,tab in dict(items=evidence,**audit(evidence)).items():
            for k in range(0,len(tab),384):output(f"errand_{key}_{k//384+1:03d}.csv",tab[k:k+384])
    confirm()
