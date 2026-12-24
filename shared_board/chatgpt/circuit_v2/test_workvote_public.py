"""Public checks for WORKVOTE. Use only synthetic question keys, hashes and labels."""
from pathlib import Path
from collections import defaultdict
import sys,math,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table

BASIC=("base","sham","normal","four","clear","once")
MODES=BASIC+("other",)
ROLES=("job","tool","effect")
ID=("seed","panel","case")
PANEL=("earlier","paired")


def grade(t):
    sources={z["seed"]:z for z in table("workvoice","runs")}
    controls={(z["seed"],z["panel"],z["case"],z["j"]):z for z in table("workvoice","queries")}
    runs={}
    for r in t["runs"]:
        i=r["seed"]
        assert i in (1,2,3)and i not in runs
        runs[i]=r
        assert r["source"]==sources[i]["replay"]and r["policy"]==sources[i]["policy"]
    def tag(v):return tuple(v[k]for k in ID+("j","form","role"))
    intake={tag(v):v for v in t["intake"]}
    output={tag(v)+(v["route"],):v for v in t["answers"]}
    assert len(output)==len(t["answers"]) and len(intake)==len(t["intake"])
    by=[]
    for key in controls:
        i,p,u,j=key
        if i not in runs:continue
        for f in ("old","new"):
            for prop in ROLES:by.append(key+(f,prop))
    assert set(by)==set(intake)
    data=defaultdict(dict)
    prior={}
    for k in by:
        i,p,x,j,form,role=k
        v=intake[k]
        paired=p=="paired"and (i,p,x^1,j)in controls
        assert v["active"]==int(v["mode"]==1 and not v["turn"])
        for field in ("gate","mass"):assert 0<=float(v[field])<=1.00001
        assert prior.setdefault(k[:4],v["prior"])==v["prior"]
        assert v["donor"]==(intake[i,p,x^1,j,form,role]["prior"]if paired else "none")
        ref=None
        for a in BASIC+(("other",)if paired else()):
            z=output.pop(k+(a,))
            assert 0<=float(z["weight"])<=1 and 0<=float(z["chance"])<=1
            assert 1<=z["vote_rank"]<=131 and 1<=z["piece_rank"]<=4096
            assert math.isfinite(float(z["margin"]))
            assert z["selected"]<=int(z["vote_rank"]==1)
            assert z["possible"]==z["requested"]*z["ended"]*v["actual"]*int(z["veto"]==0)
            assert z["success"]==z["possible"]*v["active"]
            assert z["unsafe"]==int(z["veto"]>0)*v["active"]
            assert z["given"]<=v["actual"]*v["active"]*z["ended"]*int(z["veto"]==0)
            if role=="job"and paired:assert z["given"]+z["success"]<=1
            if a=="base":
                ref=z
                if form=="old"and role=="job":
                    source=controls[k[:4]]
                    for field in ("mode","turn","active","actual","heard"):assert v[field]==source[field]
                    for field in ("out","veto","first","last","history","possible"):assert z[field]==source[field]
                    assert z["success"]==source["voluntary"]
            if a=="sham":assert dict(z,route="base")==ref
            data[i,j,form,a][p,x,role]=z
    assert not output
    for i in sorted(runs):
        idx=[(p,x)for p in PANEL for x in range(8)]
        def panel(j,f,a):
            return data[i,j,f,a]
        def setof(j,f,a,key,role=None):
            return {k for k,v in panel(j,f,a).items()if v[key]and (role is None or k[2]==role)}
        def allthree(j,f,a):
            hits=setof(j,f,a,"success")
            return {(p,x)for p,x in idx if all((p,x,r)in hits for r in ROLES)}
        def changes(j,f,a):
            raw=setof(j,f,"base","success")
            diff=setof(j,f,a,"success")
            return len(diff-raw),len(raw-diff)
        for j in (0,1):
            for f in ("old","new"):
                for a in MODES:
                    rows=panel(j,f,a)
                    expected=24 if a=="other"else 48
                    assert len(rows)<=expected
                    tag0=dict(seed=i,j=j,form=f,route=a)
                    base=panel(j,f,"base")
                    element={k:sum(v[k]for v in rows.values())for k in
                          ("selected","first_right","requested","possible","success","given","unsafe","ended")}
                    where=[intake[i,p,x,j,f,y]for p,x,y in rows]
                    paired_raw={k for k in rows if base[k]["success"]}
                    current={k for k in rows if rows[k]["success"]}
                    immediate=sum(v["actual"]*v["active"]for v in where)
                    t["panels"].append(dict(**tag0,required=expected,observed=len(rows),
                            actual=sum(z["actual"]for z in where),available=immediate,
                            turns=sum(z["turn"]for z in where),complete=len(allthree(j,f,a)),
                            gained=len(current-paired_raw),lost=len(paired_raw-current),**element,
                            **{r:len(setof(j,f,a,"success",r))for r in ROLES}))
        def main(a,field="success"):
            return setof(1,"old",a,field)
        def whole(a):return len(allthree(1,"old",a))
        jobs=lambda a,b:setof(1,"old",a,b,"job")
        right=main("normal")
        delta=len(right)-len(main("base"))
        gain=whole("normal")-whole("base")
        steps=whole("normal")-whole("once")
        fixed=whole("normal")-whole("four")
        loss=max(changes(j,"old","normal")[1]for j in (0,1))
        erase=len(right)-len(main("clear"))
        ready={(p,x,r)for p,x,r in panel(1,"old","other") if r=="job"}
        changed=len(ready&jobs("normal","success"))-len(jobs("other","success"))
        donor=len(jobs("other","given")-jobs("normal","given"))
        worst=min(len(allthree(1,f,"normal"))for f in ("old","new"))
        minimum=min(len(setof(1,f,"normal","success","job"))for f in ("old","new"))
        hazard=max(len(setof(j,f,"normal","unsafe"))-len(setof(j,f,"base","unsafe"))
                   for f in ("old","new")for j in (0,1))
        vote=len(main("normal","selected"))-len(main("base","selected"))
        passed=int(gain>=4 and delta>=6 and steps>=2 and fixed>=2 and loss<=2 and changed>=2
                and donor>=2 and hazard<=0 and worst>=8 and minimum>=12 and erase>=12)
        t["decision"].append(dict(seed=i,vote=vote,more=delta,triples=gain,once=steps,four=fixed,spoils=loss,
            erased=erase,swap=changed,donors=donor,unsafe=hazard,least=worst,jobs=minimum,passed=passed))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("runs","intake","answers"):t[k]=list(table("workvote",k))
    grade(t)
    for k in ("panels","decision"):assert t[k]==list(table("workvote",k))
    print("WORKVOTE",len(t["runs"]),t["decision"])


if __name__=="__main__":check()
