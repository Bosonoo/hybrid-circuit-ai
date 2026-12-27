"""QUILTR. Compare the paired decisions, keeping identical cases aligned."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from quilt_counts import rows,buckets,summary,TASKS
from report import output


def record(name):
    old={k:buckets(rows(k,name),"seed","arm","method")for k in TASKS}
    available=buckets(rows("availability",name),"seed","seen")
    fits=buckets(rows("fits",name),"seed","arm")
    stats=buckets(rows("summary",name),"seed","arm","method")
    details={}
    for i in range(1,4):
        for arm in ("rc","mean","gru"):
            key=i,arm,"learn"
            filtered={k:old[k][key]for k in TASKS}
            total,_,marks=summary(dict(seed=i,arm=arm,method="learn"),filtered)
            original,=stats[key]
            assert original==total
            one,=fits[i,arm]
            panel={}
            for k in TASKS:
                panel[k]=[v for v in filtered[k]if v.get("panel")!="opposed"]
            cancel=[v["hush"]for v in sum(panel.values(),[])]
            assert len(cancel)==480 and sum(cancel)==480-original["spoken"]
            deny=[v["absent"]for k in TASKS[-2:]for v in panel[k]]
            assert len(deny)==192 and sum(deny)==192-original["unknown"]
            seq=dict(groups=marks,withdraw=cancel,missing=deny,where=[v["where"]for v in panel["subjects"]])
            for k,items in panel.items():seq[k]=[v["hush"]for v in items]
            if arm=="rc":
                seq["known"]=[v["active"]for v in available[i,1]]
                assert len(seq["known"])==192
            details[i,arm]=seq,{m:one[m]for m in ("start","schedule","deck","writer","floor")}
    return details


def count():
    src,rerun=(record(tag)for tag in ("quilt","quiltr"))
    results=[]
    for key,(seq,shared)in src.items():
        i,a=key
        other,comparison=rerun[key]
        assert comparison==shared and seq.keys()==other.keys()
        result=dict(seed=i,arm=a)
        for k,x in seq.items():
            y=other[k]
            plus=sum(u<v for u,v in zip(x,y,strict=True))
            minus=sum(u>v for u,v in zip(x,y,strict=True))
            assert sum(y)-sum(x)==plus-minus
            result[k+"_repaired"]=plus
            result[k+"_spoiled"]=minus
            result[k+"_net"]=plus-minus
        if a!="rc":
            for field in ("repaired","spoiled","net"):result["known_"+field]=""
        results.append(result)
    return results


if __name__=="__main__":
    data=count()
    if sys.argv[1:]==["write"]:output("quiltr_matched_001.csv",data)
    assert data==list(rows("matched","quiltr"))
    print("QUILTR matched",len(data))
