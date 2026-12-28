"""CAUSEWAY. Recount from per-question receipts and check the frozen ARCHWAYR baseline."""
from pathlib import Path
import sys,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from archway_counts import yes
from archwayr_counts import DECK,w,pin

ARMS=("advance","source","target","register","scramble")
FIELDS=("runs","items","safety")
KEYS=("seed","family","arm","deck","depth")
INFO=("j","test","op","choice","target","at","person","possible","use_learn","reads_learn")
SAFE=("j","absent","cancel","opening","kept","mute","reset","earlier","old_cancel","old_absent","snapshot")


def select(r,keys):
    return {k:r[k]for k in keys}


def eight(values):
    assert len(values)==192
    return [int(all(values[k:k+4]+values[k+96:k+100]))for k in range(0,96,4)]


def change(a,b):
    assert len(a)==len(b)==24
    return sum(u>v for u,v in zip(a,b)),sum(u<v for u,v in zip(a,b))


def pulse(r):
    return r["depth"]if r["test"]%2 else 1


def available(r):
    return int(bool(r["possible"]&(1<<(pulse(r)-1))))


def correct(r):
    return r["person"]*yes(r,"learn")


def first(r):
    if not r["choice"]:return "command"
    if not r["person"]:return "site"
    if correct(r):return "won"
    if r["use_learn"]!=pulse(r):return "stop"
    return "spell"


def summarize(x,tag,style,ref,sham):
    assert len(x)==192
    scores=[correct(r)for r in x]
    groups=eight(scores)
    advance=eight([correct(r)for r in ref])
    scr=eight([correct(r)for r in sham])
    gain,lost=change(groups,advance)
    fixes,spoils=change(groups,scr)
    d=tag["depth"]
    record=dict(**tag,style=style,n=192,groups=24,strict=sum(groups),repaired=gain,lost=lost,
                 over_sham=fixes,under_sham=spoils,solved=sum(eight([yes(r,"learn")for r in x])),
                 nominal=sum(eight([available(r)for r in x])),
                 requests=sum(eight([r["choice"]for r in x])),addresses=sum(eight([r["person"]for r in x])),
                 both=sum(eight([r["choice"]*r["person"]for r in x])))
    for k in ("command","site","stop","spell","won"):
        record[k]=sum(first(q)==k for q in x)
    assert sum(record[k]for k in ("command","site","stop","spell","won"))==192
    for label,xs in (("near",x[:96]),("far",x[96:])):
        for name,f in (("right",correct),("available",available),("action",lambda r:r["choice"]),
                       ("address",lambda r:r["person"]),("exact",lambda r:r["use_learn"]==pulse(r)),
                       ("reads",lambda r:r["reads_learn"]),("active",lambda r:r["op"]==3),
                       ("late",lambda r:r["op"]==3 and r["use_learn"]>d),
                       ("early",lambda r:r["op"]==3 and r["use_learn"]<d)):
            record[label+"_"+name]=sum(f(q)for q in xs)
    return record


def total(runs,items,safety):
    assert w.manifest()==DECK
    meta=buckets(runs,"seed","family")
    xs=buckets(items,*KEYS)
    ys=buckets(safety,*KEYS)
    assert set(meta)==set(itertools.product((1,2,3),w.FAMILIES))
    assert set(xs)==set(ys) and len(xs)==len(meta)*len(ARMS)*8
    old={}
    for name in ("items","other","challenge","safety"):
        old[name]=buckets([r for r in rows(name,"archwayr")if r.get("source","varied")=="varied"],
                          "seed","arm","depth")
    ref=buckets(rows("fits","archwayr"),"seed","arm")
    out={k:[]for k in ("summary","checks","gate")}
    for (i,f),logs in sorted(meta.items()):
        hdr,=ref[i,f]
        run,=logs
        assert run["ref"]==hdr["result"] and run["reader"]==hdr["model"] and run["deck"]==DECK
        for a in ARMS:
            tag=dict(seed=i,family=f,arm=a)
            past=[];fresh=[];controls=[]
            for panel,depths in (("past",w.DEPTHS),("further",w.CHALLENGE)):
                more=panel=="further"
                for d in depths:
                    h=dict(**tag,deck=panel,depth=d)
                    x=xs[i,f,a,panel,d]
                    y=ys[i,f,a,panel,d]
                    previous=old["challenge"if more else "items"][i,f,d]
                    other=old["safety"if more else "other"][i,f,d]
                    if a=="advance":
                        assert [select(p,INFO)for p in x]==[select(p,INFO)for p in previous]
                        assert [select(p,SAFE)for p in y]==[select(p,SAFE)for p in other]
                    assert len(x)==384 and len(y)==96
                    assert [p["j"]for p in y]==list(range(96))
                    assert all(y[j]["snapshot"]==y[j^1]["snapshot"]for j in range(96))
                    for n,p in enumerate(x):
                        branch,j=divmod(n,96)
                        assert p["test"]==branch and p["j"]==j and p["target"]==previous[n]["target"]
                        assert not p["choice"]or p["op"]==2+branch%2
                        assert not p["person"]or p["at"]==p["target"]
                        assert 0<=p["use_learn"]<=p["reads_learn"]<=6 and 0<=p["possible"]<64
                    for t,name in enumerate(w.NAME if more else w.w.STYLES):
                        sl=slice(t*192,t*192+192)
                        tile=summarize(x[sl],h,name,xs[i,f,"advance",panel,d][sl],xs[i,f,"scramble",panel,d][sl])
                        out["summary"].append(tile)
                        (fresh if more else past).append(tile)
                    safe=dict(**h,n=96,**{k:sum(r[k]for r in y)for k in SAFE[1:-1] if k!="earlier"})
                    out["checks"].append(safe)
                    controls.append(safe)
            primary=[q for q in past if q["style"]=="familiar"and q["depth"]<=4]
            transfer=[q for q in past if q["style"]=="reworded"and q["depth"]<=4]
            assert len(fresh)==len(primary)==len(transfer)==4
            f4,f4b,f6,f6b=[q["strict"]for q in fresh]
            test=min(f4,f4b)>=12 and min(f6,f6b)>=10
            old_mark=min(q["strict"]for q in primary)>=16 and min(q["strict"]for q in transfer)>=12
            old_ok=max(q["lost"]for q in primary)<=2
            confidence=min(q[k]for q in controls for k in ("kept","absent","cancel","opening"))
            clean=confidence>=92
            net=sum(q["repaired"]-q["lost"]for q in fresh)
            sham=sum(q["over_sham"]-q["under_sham"]for q in fresh)
            worst=max(q["lost"]for q in fresh)
            effect=min(net,sham)>=12 and worst<=2
            out["gate"].append(dict(**tag,f4=f4,f4b=f4b,f6=f6,f6b=f6b,prior=int(old_mark and old_ok),
                correct=sum(q["won"]for q in fresh),requests=sum(q["command"]for q in fresh),
                sites=sum(q["site"]for q in fresh),stopping=sum(q["stop"]for q in fresh),
                spelling=sum(q["spell"]for q in fresh),ready=sum(q["nominal"]for q in fresh),
                nominal=sum(q["far_available"]for q in fresh),least=confidence,over=net,sham=sham,
                worst=worst,effect=int(effect),clean=int(clean),task=int(test),
                passed=int(old_mark and old_ok and test and clean and effect)))
    return out


def verify():
    t=total(*(list(rows(k,"causeway"))for k in FIELDS))
    for k,v in t.items():assert list(rows(k,"causeway"))==v,k
    for q in t["gate"]:
        if q["arm"]in ("advance","register"):print(q)


if __name__=="__main__":verify()
