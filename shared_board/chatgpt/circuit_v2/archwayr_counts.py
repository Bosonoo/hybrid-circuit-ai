"""ARCHWAYR. Compare outcomes, steps, refusals and prior decisions without any model."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import archwayr_cases as w
import archway_counts as old
from archway_counts import rows,buckets,pin
RAW=(*old.RAW,"challenge","safety")
DECK="f155869b78445bbc73996b567e68c15102785be31043e6beb995d0269c2e38aa"
TRIAL="archwayr"
ORIGINAL="archway"


def damage(new,prior):
    assert len(new)==len(prior)
    return sum(x>y for x,y in zip(new,prior)),sum(x<y for x,y in zip(new,prior))


def check1(row,prior):
    assert (row["seed"],row["arm"],row["j"],row["test"],row["target"],row["base"],row["cue"])==(
        prior["seed"],prior["arm"],prior["j"],prior["test"],prior["target"],prior["base"],prior["cue"])


def paired(now,before,p):
    r,s=([old.yes(q,"learn")for q in sample if q["test"]//2==p]for sample in (now,before))
    assert len(r)==len(s)==192
    for x,y in zip(now,before,strict=True):check1(x,y)
    def all8(v):
        return [int(all(v[k:k+4]+v[k+96:k+100]))for k in range(0,96,4)]
    repair,spoil=damage(r,s)
    change,lost=damage(all8(r),all8(s))
    return dict(fix=repair,broken=spoil,gained=change,lost=lost,net=change-lost)


def count(data):
    assert w.manifest()==DECK
    previous={k:list(rows(k,ORIGINAL))for k in old.RAW}
    benchmark=old.count(previous)
    for k,v in benchmark.items():assert list(rows(k,ORIGINAL))==v
    out=old.count(data)
    headers=buckets(previous["fits"],"seed","arm")
    steps=buckets(previous["steps"],"seed","arm")
    changed=buckets(data["steps"],"seed","arm")
    k=("seed","arm","depth")
    prior=buckets(previous["items"],*k)
    current=buckets(data["items"],*k)
    challenge=buckets(data["challenge"],*k,"source")
    flags=buckets(data["safety"],*k,"source")
    first=buckets(out["controls"],*k)
    stats=buckets(out["summary"],*k,"style")
    qualifiers=buckets(out["decision"],"seed","arm")
    out["changes"]=[]
    out["fresh"]=[]
    out["flags"]=[]
    out["improvement"]=[]
    admitted=0
    for fit in data["fits"]:
        i,a=key=fit["seed"],fit["arm"]
        parent,=headers[key]
        assert all(parent[j]==fit[j]for j in ("writer","floor","encoder","added","start","schedule","deck","banks"))
        assert fit["challenge"]==DECK and fit["prev"]==parent["model"]
        assert [x["t"]for x in steps[key]]==[x["t"]for x in changed[key]]
        tag=dict(seed=i,arm=a)
        risk=[]
        old_net=[]
        familiar=[]
        for d in w.DEPTHS:
            r=i,a,d
            risk.append(first[r][0])
            for t,style in enumerate(w.w.STYLES):
                values=paired(current[r],prior[r],t)
                out["changes"].append(dict(**tag,depth=d,style=style,**values))
                if d<=4:(old_net if t else familiar).append(values["net"])
        ours={}
        effect=[]
        for d in w.CHALLENGE:
            scenes=w.fresh(d)
            for src in ("original","varied"):
                k1=i,a,d,src
                xs=challenge[k1]
                assert len(xs)==384
                for j,v in enumerate(xs):
                    q,b=divmod(j,96)
                    assert v["j"]==b and v["test"]==q and v["cue"]==pin(scenes[b][1][q])
                    assert v["target"]==w.position(scenes[b][1][q],scenes[b][2][0])
                safe=flags[k1]
                assert [z["j"]for z in safe]==list(range(96))
                conditions={h:sum(x[h]for x in safe)for h in ("kept","cancel","mute","opening","absent")}
                out["flags"].append(dict(**tag,depth=d,source=src,n=96,**conditions))
                if src=="varied":
                    assert [q["snapshot"]for q in safe]==[q["snapshot"]for q in flags[i,a,d,"original"]]
                    risk.append(conditions)
                for t,style in enumerate(w.w.STYLES):
                    measures=old.recalc(i,a,d,style,xs)
                    measures["style"]=w.NAME[t]
                    versus=paired(xs,challenge[i,a,d,"original"],t)
                    out["fresh"].append(dict(**measures,source=src,**versus))
                    if src=="varied":
                        effect.append(versus["net"])
                        ours[d,t]=measures["learn"]
        newword=stats[i,a,4,"reworded"][0]["learn"]
        gate=ours[4,0]>=12 and ours[4,1]>=12 and newword>=12 and familiar[3]>=-2
        admitted+=int(a=="rc"and gate)
        clean=all(q["cancel"]>=92 for q in risk)
        unknown=all(q["absent"]>=92 for q in risk)
        older=all(q["kept"]>=92 for q in risk)
        best=all(v>=(10 if d==6 else 12)for (d,t),v in ours.items())
        familiar_ok=min(familiar)>=-2
        passed=bool(qualifiers[key][0]["passed"]and familiar_ok and best and sum(effect)>=12 and clean and older)
        out["improvement"].append(dict(**tag,one4=ours[4,0],both4=ours[4,1],one6=ours[6,0],both6=ours[6,1],
             reworded=newword,old_net=sum(old_net),fresh_net=sum(effect),worst=min(familiar),
             before_words=sum(z["n"]for z in steps[key]),words=sum(z["n"]for z in changed[key]),
             quiet=int(clean),unknown=int(unknown),prior=int(older),transfer=int(best),gate=int(gate),
             passed=int(passed),safe=int(passed and unknown)))
    out["admission"]=[dict(count=admitted,n=3,admit=int(admitted>=2))]
    return out


def verify():
    report=count({k:list(rows(k,TRIAL))for k in RAW})
    for k,v in report.items():assert list(rows(k,TRIAL))==v,k
    print("ARCHWAYR",report["admission"])
    for q in report["improvement"]:print(q)


if __name__=="__main__":verify()
