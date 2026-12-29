"""TANDEM. Verify every restart and inventory matched learning work, including pilots."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tandem_train as t
from tandem_train import place,read,sha,pin,school,STEPS,COURSES,FAMILIES,ROOT
from loom_counts import rows
from report import output


def course(h,i,c,f):
    d=place(h,i,c,f)
    p=d/"pre.json"
    if not p.exists():return None
    x=read(p)
    cfg=x["cfg"]
    assert (cfg["seed"],cfg["family"],cfg["course"])==(i,f,c)
    assert cfg["codes"]==t.code()and cfg["deck"]==list(school.proof(i,c))
    assert len(x["tape"])==110 and x["replay"]==0
    y=read(d/"fit.json")if (d/"fit.json").exists()else None
    if y:
        assert y["cfg"]==cfg and y["replay"]==10 and y["tape"][:110]==x["tape"]
        assert y["mark"]==sha(d/"writer.pt")
        assert x["total"]+y["total"]<=t.TOTAL_TIME and x["upper"]<=t.TOTAL_TIME
        school.check_manifest(y["tape"],i,c)
    log=(y or x)["tape"]
    tag=dict(seed=i,course=c,model=f)
    keys=("j","ticks","live","pieces","ordinary","hits","common","attention")
    steps=[]
    for j,r in enumerate(log,1):
        assert r["j"]==j and r["pieces"]>=r["hits"]and r["norm"]>0
        assert r["common"]==2*12*10*640**2*r["ticks"]+2*4096*640*r["pieces"]
        assert r["attention"]==(int(f=="causal")*4*12*640*r["ticks"]**2//8)
        steps.append(dict(**tag,**{k:r[k]for k in keys},samples=pin(r["samples"]),
                lr=round(r["lr"]*1.e12),nll=round(r["cost"]*1.e7),norm=round(r["norm"]*1.e7),
                lowest=round(r.get("weakest",0)*1.e9),
                **{k:r.get(k,"none")for k in ("gradient","optim")},
                weights=r.get("model","none")))
    def sumkey(name):return sum(v[name]for v in log)
    def ratio(a,b):return round(1.e6*sum(r["hits"]for r in log[a:b])/sum(r["pieces"]for r in log[a:b]))
    u=y or {}
    run=dict(**tag,source=cfg["deck"][0],initial=cfg["first"],common_start=cfg["shared"],legal=cfg["legal"],
             parameters=cfg["n"],update=len(log),replay=u.get("replay",0),cfg=pin(cfg),first=x["mark"],
             weights=u.get("mark","none"),state=log[-1]["model"],checksum=pin(steps),
             **{k:sumkey(k)for k in keys[1:]},first40=ratio(0,40),last40=ratio(-40,None),
             max_temp=max(x["warm"],u.get("warm",0)),peak=max(x["peak"],u.get("peak",0)),
             estimate_ms=round(1000*x["upper"]),pilot_ms=round(1000*x["total"]),
             continue_ms=round(1000*u.get("total",0)),tape=pin(log))
    return run,steps


def run(h):
    summaries=[];allsteps=[]
    for i in (1,2,3):
        seen={}
        for c in COURSES:
            for f in FAMILIES:
                rec=course(h,i,c,f)
                if rec is None:continue
                u,items=rec
                for (a,b),(r,previous)in seen.items():
                    assert u["common_start"]==r["common_start"] and u["legal"]==r["legal"]
                    if b==f:assert u["initial"]==r["initial"]
                    if a==c:assert all(x["samples"]==y["samples"]for x,y in zip(items,previous))
                    if u["replay"]and r["replay"]:
                        for k in ("ticks","live","pieces","ordinary","common","parameters"):assert r[k]==u[k]
                seen[c,f]=rec
                allsteps.extend(items)
                summaries.append(u)
                print("TANDEM",i,c,f,u["update"],u["last40"],u["max_temp"],u["estimate_ms"])
    assert summaries
    for k,g in (("fits",summaries),("steps",allsteps)):
        for j in range(0,len(g),640):output(f"tandem_{k}_{j//640+1:03d}.csv",g[j:j+640])
        assert g==list(rows(k,"tandem"))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run(Path(sys.argv[1]))
