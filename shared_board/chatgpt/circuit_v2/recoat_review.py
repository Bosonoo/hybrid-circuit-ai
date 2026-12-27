"""RECOAT. Review scoring separate from the registered criteria and predictions."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from recoat_mask import WRITERS,pin,STYLES,mask,buckets,rows
from recoat_marks import marks,REVIEWS
from report import output


def total(items):
    tests=buckets(items,"seed","arm")
    raw=buckets((q for q in rows("items","recoat")if q["panel"]=="story"),"seed","arm","style","j")
    summary=[]
    changes=[]
    for i in sorted(REVIEWS):
        signature,review=marks(i)
        for a in WRITERS:
            entries=tests[i,a]
            assert len(entries)==24
            formed=[]
            for r in entries:
                trial=raw[i,a,r["style"],r["j"]]
                row=trial[-2]
                assert r["piece"]==row["piece"]and r["fields"]==row["names"]and r["story"]==row["ok"]
                assert r["set_hash"]==signature and all(r[k]==v for k,v in review[r["blind"]-1].items())
                assert int(all(t["ok"]for t in trial[:-2]))==r["prior"]and trial[-1]["ok"]==r["later"]
                addresses=(r["fields"]and r["ended"]and not r["blocked"])
                adequate=all(r[k]for k in ("need","use","applies","resolves","clear"))
                assert int(adequate and addresses)==r["helpful"]
                assert r["visit"]==r["prior"]*r["helpful"]*r["later"]
                formed.append((r["style"],r["j"]))
            assert formed==[(name,j)for name in STYLES for j in range(36,48)]
            for d in (*STYLES,"both"):
                sample=[r for r in entries if d=="both"or r["style"]==d]
                def both(k):return sum(x[k]*y[k]for x,y in zip(sample[::2],sample[1::2],strict=True))
                names=("need","use","applies","resolves","clear","story","fields","prior","helpful","visit","blocked")
                summary.append(dict(seed=i,arm=a,style=d,n=len(sample),**{k:sum(r[k]for r in sample)for k in names},
                    joint=both("visit"),pairs=both("helpful"),
                    automatic_only=sum(t["story"]*(1-t["helpful"])for t in sample),
                    reading_only=sum(t["helpful"]*(1-t["story"])for t in sample),
                    repeated=sum(t["both"]*t["helpful"]for t in sample),
                    verbatim=sum(t["complete_lesson"]*t["helpful"]for t in sample)))
        for ctrl in ("w000","w111"):
            x,y=tests[i,"w101"],tests[i,ctrl]
            for k in ("story","helpful","visit"):
                changes.append(dict(seed=i,control=ctrl,metric=k,
                          matched=sum(u["piece"]==v["piece"]for u,v in zip(x,y)),
                          repaired=sum(u[k]>v[k]for u,v in zip(x,y)),spoiled=sum(u[k]<v[k]for u,v in zip(x,y))))
        all_tags=[q["blind"]for q in items if q["seed"]==i]
        assert set(all_tags)==set(range(1,len(review)+1))
        assert len({(q["blind"],q["stamp"])for q in items if q["seed"]==i})==len(review)
    return dict(summary=summary,changes=changes)


def recount():
    assert REVIEWS
    results=total(list(rows("items","recoatread")))
    assert all(v==list(rows(k,"recoatread"))for k,v in results.items())
    for r in results["summary"]:
        if r["style"]=="both":print("RECOAT",r["seed"],r["arm"],r["story"],r["helpful"],r["visit"],r["joint"])


def record(home):
    res=[]
    for i in sorted(REVIEWS):
        cards,entries=mask(home,i)
        stamp,review=marks(i)
        assert pin(cards)==stamp and len(cards)==len(review)
        for q in entries:
            judgement=review[q["blind"]-1]
            helpful=int(not q["blocked"]and q["ended"]and q["fields"]and
                        all(v for k,v in judgement.items()if k!="reason"))
            res.append(dict(**q,set_hash=stamp,**judgement,helpful=helpful,visit=helpful*q["prior"]*q["later"]))
    for k,v in dict(items=res,**total(res)).items():output("recoatread_"+k+"_001.csv",v)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if len(sys.argv)>1:record(Path(sys.argv[1]))
    recount()
