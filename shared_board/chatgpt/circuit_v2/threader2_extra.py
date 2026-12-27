"""THREADER2. Check whether a lesson about references also makes explicit words easier to lose."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import buckets,rows
from threader2_cases import extra,pin,ARMS
METHODS=("original","varied")
DIGEST="cc0a5ca84c274d99e934bfc5cb4ca666609f947eb9894c56bd39daa8a742b3bf"
LABELS=("previous","familiar","other")


def assess(trials,runs):
    cases=extra()
    assert pin(cases)==DIGEST
    group=buckets(trials,"seed","arm","lesson")
    models=buckets(runs,"seed","arm","lesson")
    assert set(group)==set(models)=={(i,a,m)for i in range(1,4)for a in ARMS for m in METHODS}
    result=defaultdict(list)
    for i in range(1,4):
        for a in ARMS:
            tag=dict(seed=i,arm=a)
            flags={}
            for m in METHODS:
                s=group[i,a,m]
                r,=models[i,a,m]
                assert r["extra"]==DIGEST and len(s)==864 and r["receipt"]==pin([q["value"]for q in s])
                assert r["initial"]==models[i,a,"original"][0]["initial"]
                assert r["schedule"]==models[i,a,"original"][0]["schedule"]
                for j,(c,v)in enumerate(zip(cases,s,strict=True)):
                    k,h,g,t,text,y,p=c
                    assert (j,k,h,g,t,pin(text),y,p)==tuple(v[u]for u in
                           ("j","frame","subject","group","role","turn","expected","position"))
                    assert v["action"]==int(y==v["predicted"]and not v["tie"])
                    assert v["focus"]==int(p==v["chosen"]and not v["equal"])
                    assert v["right"]==v["focus"]*v["action"]
                for k,label in enumerate(LABELS):
                    part=[v for v in s if v["group"]==k]
                    assert len(part)==288
                    paired=list(zip(part[::2],part[1::2],strict=True))
                    assert all(x["frame"]==y["frame"]and x["subject"]==y["subject"]for x,y in paired)
                    correct=[x["right"]*y["right"]for x,y in paired]
                    flags[m,k]=correct
                    result["fresh"].append(dict(**tag,lesson=m,condition=label,pairs=sum(correct),
                        all_six=sum(all(correct[q:q+6])for q in range(0,144,6)),
                        action=sum(x["action"]*y["action"]for x,y in paired),
                        focus=sum(x["focus"]*y["focus"]for x,y in paired),
                        back=sum(q["chosen"]==0 for q in part),wrong_site=sum(not q["focus"]for q in part),
                        misread=sum((q["chosen"]==0)!=(k==0)for q in part),stop=sum(q["predicted"]==1 for q in part)))
            passes=[]
            for k,v in enumerate(LABELS):
                before,after=[flags[m,k]for m in METHODS]
                gains=sum(x<y for x,y in zip(before,after))
                losses=sum(x>y for x,y in zip(before,after))
                net=gains-losses
                passes.append(int(sum(after)>=96 and net>=(12 if k==0 else -4)))
                result["changes"].append(dict(**tag,condition=v,before=sum(before),now=sum(after),
                    gains=gains,losses=losses,net=net,passed=passes[-1]))
            result["transfer"].append(dict(**tag,conditions=sum(passes),passed=int(all(passes))))
    return result


def verify():
    fits=list(rows("xrun","threader2"))
    shadow=assess(list(rows("xtest","threader2")),fits)
    for k,v in shadow.items():assert v==list(rows(k,"threader2")),k
    for m,label in zip(METHODS,("threader","threader2"),strict=True):
        orig=buckets(rows("fits",label),"seed","arm")
        for r in fits:
            if r["lesson"]!=m:continue
            f,=orig[r["seed"],r["arm"]]
            assert all(f[t]==r[t]for t in ("model","writer","initial","exposure","practice","schedule"))
    print("THREADER2",len(fits),"fits",len(fits)*864,"additional probes",shadow["transfer"])


if __name__=="__main__":verify()
