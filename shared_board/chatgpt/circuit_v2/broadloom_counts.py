"""BROADLOOM anonymous re-score, no fitted model or transcripts needed."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loom_counts as c
import broadloom_cases as w

ARMS=("prior","current")
STEPS=("intro","owner","gap","implied","revoke","direct")
TWINS=("present","absent","to_absent","to_present")


def labelled(group,key):
    return [dict(course=key,**r)for r in group]


def serial(rows):
    out=defaultdict(list)
    for (key,i),v in sorted(c.buckets(rows,"course","seed").items()):
        assert [r["j"]for r in v]==list(range(96))
        assert all(0<=r[k]<2048 for r in v for k in ("exact","raw","routed","tied","bad","hush"))
        path=63
        all0=[r["exact"]&path==path for r in v]
        no=1+4+16+64+256+1024
        # The two control exchanges are reported separately. A missing bank
        # paired with a present base state should still inhibit the reply.
        speech=96*no.bit_count()-c.total(v,"exact",no)
        speech_raw=96*no.bit_count()-c.total(v,"raw",no)
        both=sum(r["exact"]&384==384 for r in v)
        swap=sum(r["exact"]&1536==1536 for r in v)
        groups=sum(all(all0[j:j+4])for j in range(0,96,4))
        complete=sum(all0)
        f=defaultdict(int)
        for r in v:f[next((STEPS[k]for k in range(6)if not (r["exact"]>>k)&1),"complete")]+=1
        for k,t in enumerate((*STEPS,"replacement",*TWINS)):
            flag=1<<k
            out["stages"].append(dict(course=key,seed=i,stage=t,n=96,first_failure=f[t],
                **{q:c.total(v,q,flag)for q in ("exact","raw","routed","tied","bad","hush")}))
        result=int(complete>=80 and groups>=18 and min(both,swap)>=86 and speech==speech_raw==0)
        out["sequence"].append(dict(course=key,seed=i,n=96,complete=complete,groups=groups,both=both,
               swap=swap,unwanted=speech,unwanted_raw=speech_raw,pass_serial=result))
    return out


def calculate(t):
    tab=serial(t["histories"])
    indexes={}
    for key in ARMS:
        runs=[r for r in t["runs"]if r["course"]==key]
        if not runs:continue
        seeds={r["seed"]for r in runs}
        assert len(runs)==len(seeds)
        old={}
        for kind,per in (("prior",192),("items",1056)):
            a=[r for r in t[kind]if r["course"]==key]
            assert len(a)==len(seeds)*per
            old[kind]=a+[v for v in c.rows(kind)if v["arm"]in ("writer","pool")and v["seed"]in seeds]
        g=c.grade(old)
        for x in g["gates"]:indexes[key,x["seed"]]=x
        for k,val in g.items():tab[k]+=labelled([row for row in val if row.get("arm")not in ("writer","pool")],key)
    lookup={(r["course"],r["seed"]):r for r in tab["sequence"]}
    assert set(lookup)==set(indexes)
    for i in (1,2,3):
        if not all((q,i)in lookup for q in ARMS):continue
        a,b=(lookup[q,i]for q in ARMS)
        x,y=(indexes[q,i]for q in ARMS)
        gain=a["both"]-b["both"]
        result=int(a["pass_serial"]and x["passed"]and gain*100>=15*96)
        tab["decision"].append(dict(seed=i,prior=a["both"],current=b["both"],difference=gain,
               original=x["passed"],retain=x["retain"],serial=a["pass_serial"],passed=result))
        groups=c.buckets(t["histories"],"seed","course")
        for k,name in enumerate((*STEPS,"replacement",*TWINS)):
            pairs=list(zip(groups[i,"current"],groups[i,"prior"],strict=True))
            flag=1<<k
            tab["switches"].append(dict(seed=i,stage=name,n=96,
                repaired=sum(bool(v["exact"]&~u["exact"]&flag)for u,v in pairs),
                lost=sum(bool(u["exact"]&~v["exact"]&flag)for u,v in pairs)))
    return tab


def test():
    study={k:list(c.rows(k,"broadloom")) for k in ("runs","lessons","prior","items","histories","curve")}
    result=calculate(study)
    for k,v in result.items():assert v==list(c.rows(k,"broadloom")),k
    lessons=study["lessons"]
    assert len(lessons)==len(study["runs"])>0
    by=c.buckets(study["curve"],"seed","course")
    proofs={(row["seed"],row["course"]):row for row in lessons}
    assert set(by)==set(proofs)
    for (i,course),curve in by.items():
        assert [r["step"]for r in curve]==list(range(1,2049))
        assert all(0<=r["pairs"]<=12 and r["active"]==36 and r["depth"]<=48 and
                   r["hush"]<=r["silent"]and r["decisions"]<=92 for r in curve)
        if (i,"prior")in by:
            assert [r["digest"]for r in by[i,"prior"]]==[r["digest"]for r in curve]
            assert all(proofs[i,"prior"][k]==proofs[i,course][k]for k in
                       ("parent","first","active","input_hash","signals","primary","contexts"))
    print("BROADLOOM verified",len(by),"fits",len(study["histories"]),"serial trials",
          sum(r["passed"]for r in result["decision"]),"passes in",len(result["decision"]),"comparisons")


if __name__=="__main__":
    assert not sys.flags.optimize
    test()
