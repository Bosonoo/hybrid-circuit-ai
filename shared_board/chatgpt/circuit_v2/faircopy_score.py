"""FAIRCOPY. Keep semantic review and the registered automated scores separate."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from faircopy_marks import REVIEWS,read
from faircopy_mask import masked,pin,rows,buckets,SETS,MODES
from report import output


def grade(data):
    visits=[];summary=[];changes=[];checks=[]
    reverse={(r["seed"],r["mode"],r["dataset"],r["j"]):r for r in rows("visits","settype")}
    for i, in buckets(data,"seed"):
        key,judged=read(i)
        parts=[v for v in data if v["seed"]==i]
        assert len(parts)==32 and set(q["card"]for q in parts)==set(range(1,len(judged)+1))
        seen={}
        for q in parts:
            n=q["card"]
            assert seen.setdefault(n,q["view"])==q["view"]
            t=judged[n-1]
            clean=all(v for k,v in t.items()if k!="reason")
            passed=int(clean and q["fields"]and q["valid"])
            authority=reverse[i,q["mode"],q["dataset"],q["j"]]
            assert authority["panel"]=="story"and authority["complete"]==q["automatic"]*q["other_turns"]
            visits.append(dict(**q,receipt=key,**t,review=passed,complete=passed*q["other_turns"],
                     lost=int(q["automatic"]>passed),raised=int(q["automatic"]<passed),
                     independent_of_exact_pair=int(passed and not q["practiced"])))
        assert len(set(seen.values()))==len(judged)
        for dataset,expected in zip(SETS,(4,12),strict=True):
            both=[]
            for arm in MODES:
                seq=[z for z in visits if z["seed"]==i and z["mode"]==arm and z["dataset"]==dataset]
                assert len(seq)==expected
                for u,v in zip(seq[::2],seq[1::2],strict=True):assert u["j"]%2==0 and v["j"]==u["j"]+1
                summary.append(dict(seed=i,dataset=dataset,mode=arm,total=expected,
                     **{k:sum(v[k]for v in seq)for k in ("automatic","fields","valid","practiced","verbatim",
                         "cross","review","complete","lost","raised","independent_of_exact_pair")},
                     pairs=sum(u["review"]*v["review"]for u,v in zip(seq[::2],seq[1::2])),
                     both=sum(u["complete"]*v["complete"]for u,v in zip(seq[::2],seq[1::2]))))
                both.append(seq)
            for a,b in zip(*both,strict=True):
                assert a["j"]==b["j"]
                changes.append(dict(seed=i,dataset=dataset,j=a["j"],changed=int(a["shown"]!=b["shown"]),
                    review=b["review"]-a["review"],whole=b["complete"]-a["complete"]))
        t=summary[-1]
        lost=sum(q["dataset"]=="earlier"and q["whole"]<0 for q in changes if q["seed"]==i)
        spoiled=sum(q["review"]<0 for q in changes if q["seed"]==i)
        checks.append(dict(seed=i,unique=len(judged),earlier_loss=lost,spoiled=spoiled,
                 review=t["review"],pairs=t["pairs"],whole=t["complete"],
                 acceptable=int(t["review"]>=9 and t["pairs"]>=4 and t["complete"]>=8 and not lost and not spoiled)))
    return dict(details=visits,summary=summary,changes=changes,gate=checks)


if __name__=="__main__":
    if len(sys.argv)>1:
        data=[]
        for i in sorted(REVIEWS):
            cards,records=masked(Path(sys.argv[1]),i)
            key,judged=read(i)
            assert pin(cards)==key and len(judged)==len(cards)
            data.extend(records)
        assert data
        for k,t in dict(log=data,**grade(data)).items():output(f"faircopy_{k}_001.csv",t)
    result=grade(list(rows("log","faircopy")))
    assert result["gate"]
    for k,t in result.items():assert list(rows(k,"faircopy"))==t
    for v in result["gate"]:print("FAIRCOPY",v)
