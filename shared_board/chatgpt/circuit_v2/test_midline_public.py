"""Local, no torch. Recount the MIDLINE scores from public tables and both unchanged CARRIAGE controls."""
from pathlib import Path
from collections import defaultdict
import sys,csv,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_carriage_public as base

SOURCE=("runs","visits","wording","writers")
DATA=SOURCE+("more","lineage","items","steps")
TARGETS={"reset":"after","combined":"anchor","anchor":""}


def unit(t,ref,i,a):
    def get(rows,key,arm):
        return [v for v in rows[key] if int(v["seed"])==i and v["arm"]==arm]
    def rows(key):
        old=get(ref,key,"before")
        mine=[dict(v,arm="after")for v in get(t,key,a)]
        assert mine and old
        if key=="writers":
            baseline,=get(ref,key,"baseline")
            witness,=get(t,key,"baseline")
            assert all(str(v)==str(baseline[k])for k,v in witness.items()if k in baseline)
            old=[baseline]+old
        return mine+old
    ret=base.derive({key:rows(key)for key in SOURCE})
    out={key:[dict(r,arm=a)for r in block if r["arm"]=="after"]for key,block in ret.items()}
    par,=get(t,"lineage",a)
    run,=get(t,"runs",a)
    source,=get(ref,"runs","after")
    first,=get(ref,"writers","baseline")
    assert par["variant"]==a and par["branch"]==("review"if a=="reset"else a)
    assert par["prepared"]==run["parent"]and par["learned"]!=par["opening"]
    assert par["original"]==first["whole"]
    assert par["trace"]==par["opening"if a=="reset"else "learned"]
    assert (par["base"]==par["prepared"])==(a!="reset")
    assert all(len(par[v])==64 for v in ("base","prepared","unaffected","opening","learned","prior","trace","receipt","formfile"))
    assert par["formfile"]==par["repeat"]
    if a=="reset": assert par["base"]==source["parent"]and run["fixed"]==source["fixed"]
    for f in ("course","chain","patterns","version"):
        assert run[f]==source[f]
    steps=get(t,"steps",a)
    assert [int(v["step"])for v in steps]==list(range(1,1025))
    for v in steps:
        j=int(v["step"])
        rate=.0003*min(1,j/50)*(.1+.45*(1+math.cos(math.pi*max(0,j-50)/974)))
        assert math.isclose(float(v["rate"]),rate,abs_tol=1e-14)
        assert all(math.isfinite(float(v[k]))and float(v[k])>=0 for k in
                    ("loss","norm","station","worker","writing","prior"))
    old=get(t,"items",a)
    w,=get(t,"writers",a)
    assert len(old)==24
    assert int(w["form_cause"])==sum(int(q["form"])*int(q["cause"])for q in old)
    assert all(int(w[k])==sum(int(q[k])for q in old)for k in ("form","both","stated","cause","unsolicited"))
    matched=get(t,"more",a)
    plain=get(t,"wording",a)
    assert [int(v["form"])for v in matched]==list(range(9))
    replies=[]
    for j,r in enumerate(matched):
        bits=r["passed"]
        assert len(bits)==115 and bits[0]=="x"and set(bits[1:])<={"0","1"}
        yes={k for k,u in enumerate(bits[1:])if u=="1"}
        replies.append(yes)
        if j<4:
            z=plain[j]
            assert z["question"]==r["question"]and z["replies"]==r["replies"]
            assert int(z["complete"])==int(r["correct"])and int(z["raw"])==int(r["unconstrained"])
        assert len(yes)==int(r["correct"])and len(yes-replies[0])==int(r["repair"])
        assert len(replies[0]-yes)==int(r["spoil"])
    assert len(set.intersection(*replies))==int(matched[-1]["intersection"])
    assert all(int(r["intersection"])==int(matched[-1]["intersection"])for r in matched)
    transfer,=out["transfer"]
    transfer.update(worst=min(map(len,replies[1:])),intersection=len(set.intersection(*replies)),
                    supplied=min(v["following_both"]for v in out["evidence"]if v["part"]==2))
    return out


def compare(t,controls,allresults,i,a):
    row=allresults[i,a]
    baseline=TARGETS[a]
    prev=controls.get((i,baseline))if a=="reset"else allresults.get((i,baseline))
    tag=dict(seed=i,arm=a,reference=baseline or "none")
    broad=int(row["rule"]and row["worst"]>=90)
    proof=int(row["supplied"]>=24)
    ready=int(bool(prev))
    diff=[row[x]-int(prev[x])if ready else ""for x in ("known","novel")]
    gain=int(ready and min(diff)>=6)
    # Keep both the original comparator gain over Before and the additional paired gain.
    useful=int(gain and row["joined"])
    history=int(useful and row["complete"]and broad and proof)
    return dict(**tag,ready=ready,known=diff[0],novel=diff[1],advantage=gain,broad=broad,control=proof,
                useful=useful,all_pass=history)


def derive(t):
    out=defaultdict(list)
    ref={k:base.rows(k)for k in SOURCE}
    c={(int(r["seed"]),r["arm"]):r for r in base.derive(ref)["transfer"]}
    jobs=sorted((int(r["seed"]),r["arm"])for r in t["runs"])
    assert len(jobs)==len(set(jobs))and 1<=len(jobs)<=9
    for i,a in jobs:
        assert i in (1,2,3)and a in TARGETS
        for k,block in unit(t,ref,i,a).items():out[k].extend(block)
    z={(v["seed"],v["arm"]):v for v in out["transfer"]}
    assert set(z)==set(jobs)
    out["decisions"]=[compare(t,c,z,i,a)for i,a in jobs]
    return out


def test():
    t={key:base.rows(key,"midline")for key in DATA}
    for k,block in derive(t).items():
        assert [{u:str(v)for u,v in r.items()}for r in block]==base.rows(k,"midline")
    print("MIDLINE",len(t["runs"]),"verified endpoints",len(t["visits"]),"held and practice branches")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test()
