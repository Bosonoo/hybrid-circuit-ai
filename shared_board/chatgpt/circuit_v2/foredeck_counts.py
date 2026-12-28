"""FOREDECK. Locate return failures without granting the privileged arms any action credit."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from seedbed_cases import cases,pin

ARMS=("natural","relay","drive","together","wrongrelay","wrongdrive","wrongtogether")
PANELS=("select","recast","cancel")


def total(runs,items):
    assert runs
    parents={r["seed"]:r for r in rows("runs","seedbed")}
    index=buckets([u for u in rows("items","seedbed")if u["arm"]=="held"and u["draw"]==0],"seed","panel")
    groups=buckets(items,"seed")
    stats=[];effects=[];gate=[]
    for run in runs:
        i=run["seed"];entries=groups[i,]
        assert parents[i]["model"]==run["model"]and parents[i]["exam"]==run["parent"]
        assert pin(entries)==run["items"]and len(entries)==len(ARMS)*3*12
        by=buckets(entries,"panel","arm")
        for p in PANELS:
            st=by[p,"natural"]
            for old,new in zip(index[i,p],st,strict=True):
                assert all(old[k]==new[k]for k in ("j","prompt","reply","attempt","ended","pieces","invalid"))
            for a in ARMS:
                g=by[p,a]
                assert [r["j"]for r in g]==list(range(12))
                for r,base,q in zip(g,st,cases(p),strict=True):
                    assert r["prompt"]==base["prompt"]==pin(q["cue"])
                    assert bool(r["num"])==bool(p!="cancel"and r["pieces"])
                    if a in ("drive","wrongdrive"):assert r["deck"]==base["deck"]
                    if a=="natural":assert r["site"]==-1
                    else:assert r["site"]>=0
                stats.append(dict(seed=i,panel=p,arm=a,n=12,
                    **{k:sum(r[k]for r in g)for k in ("assigned","opposite","mentioned","foil","invalid","silent","ended","echo")},
                    changed=sum(r["reply"]!=z["reply"]for r,z in zip(g,st))))
        for a in ("relay","drive","together"):
            def take(w):return by["select",w]+by["recast",w]
            current,base,wrong=map(take,(a,"natural","wrong"+a))
            clean=True
            for name in (a,"wrong"+a):
                clean&=not any(w["invalid"]>z["invalid"]for w,z in zip(take(name),base))
                clean&=not any(w["silent"]<z["silent"]or w["invalid"]>z["invalid"]
                    for w,z in zip(by["cancel",name],by["cancel","natural"]))
            for r,z,t in zip(current,base,wrong,strict=True):
                assert (r["panel"],r["j"])==(z["panel"],z["j"])==(t["panel"],t["j"])
                assert r["site"]!=t["site"]
                effects.append(dict(seed=i,arm=a,panel=z["panel"],j=z["j"],
                    same=int(r["reply"]==t["reply"]),first=z["mentioned"],chosen=r["mentioned"],
                    rival=t["mentioned"],misled=t["foil"],switch=int(r["mentioned"]and t["foil"])))
            linked=sum(r["assigned"]for r in current)
            bad=sum(r["assigned"]for r in wrong)
            chosen=sum(r["mentioned"]for r in current)
            other=sum(r["foil"]for r in wrong)
            loss=sum(u["mentioned"]<v["mentioned"]for u,v in zip(current,base))
            initial=sum(r["mentioned"]for r in base)
            up=chosen-initial
            gate.append(dict(seed=i,arm=a,linked=linked,bad=bad,baseline=initial,chosen=chosen,delta=up,
                gained=up+loss,lost=loss,opposite=other,both=sum(u["mentioned"]*v["foil"]for u,v in zip(current,wrong)),
                same=sum(u["reply"]==v["reply"]for u,v in zip(current,wrong)),clean=int(clean),
                visible=int(a!="drive"and linked>=20 and bad<=4),
                movement=int(up>=12 and loss<=2 and other>=12 and clean)))
    return dict(summary=stats,comparisons=effects,gate=gate)


def verify():
    scored=total(list(rows("runs","foredeck")),list(rows("items","foredeck")))
    for k,v in scored.items():assert list(rows(k,"foredeck"))==v
    for r in scored["gate"]:print("FOREDECK",r)


if __name__=="__main__":verify()
