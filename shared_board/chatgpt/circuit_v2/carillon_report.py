"""CARILLON. Publish only numerical effects and fingerprints of the private histories."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from carillon_run import fit,pin,setup,folder,controls,cases
from carillon_fresh import recall
from carillon_cases import PANELS
from swivel_material import load
from treble_fit import folder as previous
from carillon_fit import ROOT
from stencil_counts import rows
from midpoint_counts import masks
from report import output
import carillon_counts as public

COLUMNS=("step","batch","mirror","pieces","terms","voice","active","more","yes","new_yes",
         "total","align","sweep","command2","norm","twins","recent")


def collect(h,i):
    d=folder(h,i)
    header,_=controls(h,i)
    practice=load(h,i,header["cfg"],"voice")[1]
    design=cases.old.audit(i)
    base,again=[recall(d,p)for p in ("exam","repeat")]
    proof=base["proof"]
    assert proof==again["proof"] and proof["config"]==header and max(base["seconds"],again["seconds"])<7200
    out={k:[] for k in public.RAW[1:]}
    for a in cases.ARMS:
        tag=dict(seed=i,arm=a)
        model=header["models"][a]
        obs=[]
        individual=[]
        for p in public.PANELS:
            part=proof["panels"][p]
            for j,(y,scores)in enumerate(zip(part["choices"][a],part["logs"][a],strict=True)):
                slots={f"{prefix}{n}_{r}_{k}":t for prefix,g in (("p",y),("l",scores))
                           for n,row in enumerate(g) for r,values in enumerate(row) for k,t in enumerate(values)}
                obs.append(dict(**tag,panel=p,index=j,text=pin(cases.block(j)if p=="carillon"else cases.previous.block(j)if p=="treble"else cases.old.block(j)if p=="swivel"else cases.old.prior.block(p,j)),readout=pin(y),
                             logits=pin(scores),**masks(y),**slots))
        part=proof["panels"]["solo"]
        for j,(u,scores)in enumerate(zip(part["choices"][a],part["logs"][a],strict=True)):
            individual.append(dict(**tag,j=j,text=pin(cases.old.prior.solo()[j]),decision=u[0],lead=u[1],gap=u[2],
                                   **{f"l{k}":t for k,t in enumerate(scores)}))
        out["singles"].extend(individual)
        out["items"].extend(obs)
        out["models"].append(dict(**tag,**model,trials=pin(obs),single=pin(individual)))
        _,r=fit.load(h,i,a,header["cfg"])
        site=(previous if a=="source"else folder)(h,i,a)
        early=fit.read(site/"pre.json")
        stamp=practice
        distinct=design["distinct"]["voice"]
        train=r["cfg"]
        z=[dict(**tag,**{k:t[k]for k in COLUMNS},native=t.get("native",-1),labels=t.get("labels","none"),
                correct=t.get("correct",-1),extra=t.get("extra",-1),strength=t.get("strength",-1),
                ordinary=t.get("ordinary",-1),truth=t.get("truth","none"),pair=t.get("pair",-1),
                joined=t.get("joined",-1),private_lead=t.get("private_lead",-1),
                private_other=t.get("private_other",-1),log=pin(t)) for t in r["rows"]]
        out["steps"].extend(z)
        out["fits"].append(dict(**tag,distinct=distinct,aux_ppm=train.get("aux_ppm",0),parts_ppm=train.get("parts_ppm",0),material=pin(stamp),tokens=stamp["tokens"],
                       valid=stamp["words"],cache_ms=round(1000*stamp["seconds"]),
                       start=train["start"],end=r["rows"][-1]["model"],count=train["n"],
                       rate_ppm=round(1.e6*train["lr"]),replay=r["replayed"],order=train["order"],config=pin(train),
                       hundred=r["receipts"]["100"]["file"],half=r["receipts"]["512"]["file"],
                       final=r["receipts"]["1024"]["file"],words=sum(q["pieces"]+q["terms"]for q in z),
                       recent=sum(q["recent"]for q in z[-32:]),pairs=sum(q["twins"]for q in z[-32:]),
                       updates=pin(z),first_ms=round(1000*early["seconds"]),resume_ms=round(1000*r["seconds"])))
    info=header["cfg"]
    keys={p:proof["panels"][p]["features"]for p in PANELS}
    gaps=proof["direct"]
    charge=dict(seed=i,design=pin(cases.audit(i)),prior=pin(header["models"]["source"]),actor=info["actor"],package=info["file"],source=info["source"],
                 count=52775357,earlier=proof["previous"],fresh=proof["extra"],fresh_code=proof["fresh_code"],
                 exam=base["digest"],restored=again["digest"],code=pin(header["code"]),
                 config=pin(header),inputs=pin(practice),words=practice["words"],
                 feature_ppm=round(1.e6*max(q["gap"]for q in gaps.values())),
                 maxlog_ppm=round(1.e6*max(q["logit"]for q in gaps.values())),charge=0,**keys,
                 ms=round(1000*base["seconds"]),repeat_ms=round(1000*again["seconds"]),
                 material_ms=round(1000*practice["seconds"]),**{k:pin(v)for k,v in out.items()})
    return dict(runs=[charge],**out)


def report(h):
    out={k:[]for k in public.RAW}
    for i in (1,2,3):
        site=h/ROOT/str(i)
        assert site.resolve()==site
        if (site/"fresh_repeat.json").is_file():
            for k,v in collect(h,i).items():out[k].extend(v)
    assert out["runs"]
    out.update(public.total(out))
    for k,v in out.items():
        n=144 if k=="items" else 1024 if k=="steps" else 720
        for j in range(0,len(v),n):output(f"carillon_{k}_{j//n+1:03d}.csv",v[j:j+n])
        assert v==list(rows(k,"carillon"))
    public.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
