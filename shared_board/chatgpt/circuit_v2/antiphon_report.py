"""ANTIPHON. Check the isolated lessons, earlier decisions and exact repeated outputs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from antiphon_run import fit,pin,setup,recall,folder,controls,cases,PANELS
from antiphon_material import load,ROOT,base as original,original as control
from stencil_counts import rows
from midpoint_counts import masks
from report import output
import antiphon_counts as public

COLUMNS=("step","batch","mirror","pieces","terms","voice","active","more","yes","new_yes",
         "total","align","sweep","command2","norm","twins","recent")


def collect(h,i):
    d=folder(h,i)
    header,_=controls(h,i)
    _,practice=control.load(h,i,original(header["cfg"]))
    _,aux=load(h,i,header["cfg"])
    design=cases.audit(i)
    base,again=[recall(d,p)for p in ("exam","repeat")]
    proof=base["proof"]
    assert proof==again["proof"] and proof["config"]==header and max(base["seconds"],again["seconds"])<7200
    out={k:[] for k in public.RAW[1:]}
    for a in cases.ARMS:
        tag=dict(seed=i,arm=a)
        model=header["models"][a]
        obs=[]
        individual=[]
        short=[]
        for p in public.PANELS:
            part=proof["panels"][p]
            for j,(y,scores)in enumerate(zip(part["choices"][a],part["logs"][a],strict=True)):
                slots={f"{prefix}{n}_{r}_{k}":t for prefix,g in (("p",y),("l",scores))
                           for n,row in enumerate(g) for r,values in enumerate(row) for k,t in enumerate(values)}
                obs.append(dict(**tag,panel=p,index=j,text=pin(cases.block(p,j)),readout=pin(y),
                             logits=pin(scores),**masks(y),**slots))
        part=proof["panels"]["solo"]
        for j,(u,scores)in enumerate(zip(part["choices"][a],part["logs"][a],strict=True)):
            individual.append(dict(**tag,j=j,text=pin(cases.prompts("solo")[j]),decision=u[0],lead=u[1],gap=u[2],
                                   **{f"l{k}":t for k,t in enumerate(scores)}))
        part=proof["panels"]["plain"]
        for j,(u,scores)in enumerate(zip(part["choices"][a],part["logs"][a],strict=True)):
            short.append(dict(**tag,j=j,text=pin(cases.plain()[j]),decision=u[0],lead=u[1],gap=u[2],
                              **{f"l{k}":t for k,t in enumerate(scores)}))
        out["plain"].extend(short)
        out["singles"].extend(individual)
        out["items"].extend(obs)
        out["models"].append(dict(**tag,**model,trials=pin(obs),single=pin(individual),plain=pin(short)))
        _,r=fit.load(h,i,a,header["cfg"])
        train=r["cfg"]
        site=(control.folder if a=="choice"else folder)(h,i,a)
        early=fit.read(site/"pre.json")
        z=[dict(**tag,**{k:t[k]for k in COLUMNS},base=t.get("native",t["total"]),
               extra=t.get("extra",0),correct=t.get("correct",0),aux=t.get("auxiliary",0),
               padded=t.get("padded",0),targets=t.get("targets",pin([])),log=pin(t))for t in r["rows"]]
        out["steps"].extend(z)
        out["fits"].append(dict(**tag,aux=sum(q["aux"]for q in z),tail=sum(q["correct"]for q in z[-32:]),
                       start=train["start"],end=r["rows"][-1]["model"],count=train["n"],
                       rate_ppm=round(1.e6*train["lr"]),replay=r["replayed"],order=train["order"],config=pin(train),
                       hundred=r["receipts"]["100"]["file"],half=r["receipts"]["512"]["file"],
                       final=r["receipts"]["1024"]["file"],words=sum(q["pieces"]+q["terms"]for q in z),
                       recent=sum(q["recent"]for q in z[-32:]),pairs=sum(q["twins"]for q in z[-32:]),
                       updates=pin(z),first_ms=round(1000*early["seconds"]),resume_ms=round(1000*r["seconds"])))
    info=header["cfg"]
    keys={"features_"+p:proof["panels"][p]["features"]for p in PANELS}
    gaps=proof["direct"]
    charge=dict(seed=i,design=info["design_new"],prior=info["proof"],actor=info["actor"],package=info["file"],source=info["source"],
                 count=52775357,exam=base["digest"],restored=again["digest"],code=pin(header["code"]),
                 config=pin(header),inputs=pin(practice),words=practice["words"],tokens=practice["tokens"],
                 isolated=pin(aux),unique=design["fresh"]["count"],previous=design["old"],
                 short_words=aux["words"],short_tokens=aux["tokens"],instances=aux["instances"],pieces=aux["pieces"],
                 feature_ppm=round(1.e6*max(q["gap"]for q in gaps.values())),
                 maxlog_ppm=round(1.e6*max(q["logit"]for q in gaps.values())),charge=0,**keys,
                 ms=round(1000*base["seconds"]),repeat_ms=round(1000*again["seconds"]),
                 material_ms=round(1000*aux["seconds"]),**{k:pin(v)for k,v in out.items()})
    return dict(runs=[charge],**out)


def report(h):
    out={k:[]for k in public.RAW}
    for i in (1,2,3):
        site=h/ROOT/str(i)
        assert site.resolve()==site
        if (site/"repeat.json").is_file():
            for k,v in collect(h,i).items():out[k].extend(v)
    assert out["runs"]
    out.update(public.total(out))
    for k,v in out.items():
        n=120 if k=="items" else 1024 if k=="steps" else 720
        for j in range(0,len(v),n):output(f"antiphon_{k}_{j//n+1:03d}.csv",v[j:j+n])
        assert v==list(rows(k,"antiphon"))
    public.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
