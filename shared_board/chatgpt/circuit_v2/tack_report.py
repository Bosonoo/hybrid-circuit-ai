"""TACK export. Check optimiser resumes, per-line controls and counterbalanced groups."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tack_run as run
import tack_counts as public
import tack_shared as sharing
from tack_run import fit,verified,pin,read,place,setup,ARMS,N,PANELS,cases
from report import output


def completed(d):
    return all(run.path(d,n,k).is_file()for k in ("exam","repeat")for n in range(N))


def elapsed(d,cfg,i):
    """Retain every scored and partial block, including native work abandoned at a cutoff."""
    times=[]
    for method,site in (("serial",d),("shared",d/"shared")):
        assert site.resolve()==site
        for phase in ("check","exam","repeat"):
            for n in range(N):
                if not run.path(site,n,phase).is_file():continue
                z=(sharing.block(site,d,cfg,n,phase)if method=="shared"else verified(d,n,phase,cfg))
                fields=z.get("cost",{})
                times.append(dict(seed=i,method=method,stage=phase,n=n,
                    digest=z["digest"],ms=round(z["seconds"]*1000),script=z.get("script",cfg["code"]),
                    **{k:fields.get(k,-1)for k in ("calls","hits","steps","saved")}))
    return times


def collect(h,i):
    cfg,history,models=run.stamp(h,i)
    proof=cases.audit(i)
    d=place(h,i)
    assert pin(proof)==public.STAMP[i-1]==cfg["inputs"]
    assert public.PANELS==PANELS
    data={k:[]for k in public.RAW[1:]}
    for a in cases.TRAIN:
        tag=dict(seed=i,arm=a)
        r=read(place(h,i,a)/"fit.json")
        start=read(place(h,i,a)/"pre.json")
        assert pin(r)==cfg["controls"][a]["record"]
        rr=[]
        for v in r["rows"]:
            q=dict(v)
            q.update(weights=q.pop("model","none"),adam=q.pop("optimizer","none"))
            rr.append(dict(**tag,**q))
        data["steps"].extend(rr)
        c=r["cfg"]
        data["fits"].append(dict(**tag,params=c["n"],config=pin(c),start=c["init"],
              end=cfg["controls"][a]["params"],rate_ppm=round(1.e6*c["rate"]),
              parent=c["parent"],replay=r["replay"],course=proof["words"][a],
              distinct=proof["distinct"][a],first=r["marks"]["100"]["file"],
              half=r["marks"]["512"]["file"],final=r["marks"]["1024"]["file"],
              rows=pin(rr),prior=pin(start["rows"]),ms=round(1000*start["seconds"]),
              resumed_ms=round(1000*r["seconds"])))
    site=d if completed(d)else d/"shared"
    assert completed(site)
    data["times"]=elapsed(d,cfg,i)
    method="serial" if site==d else "shared"
    for n in range(N):
        first,second=[verified(site,n,p,cfg)for p in ("exam","repeat")]
        assert first["proof"]==second["proof"]
        v=first["proof"]
        lines=[]
        for a in ARMS:
            for p in PANELS:
                texts=run.item(i,n,p)
                for j,(e,(s,y,_)) in enumerate(zip(v["readings"][a][p],texts,strict=True)):
                    assert e["request"]==pin(s)and e["goal"]==y and e["requested"]==cases.label(s,y)
                    lines.append(dict(seed=i,arm=a,n=n,panel=p,idx=j,**e))
        data["lines"].extend(lines)
        data["cases"].append(dict(seed=i,n=n,lines=pin(lines),states=v["states"],
              proof=first["digest"],repeat=second["digest"],ms=round(first["seconds"]*1000),
              again=round(second["seconds"]*1000)))
    data["runs"]=[dict(seed=i,design=pin(proof),parent=pin(history),pack=cfg["pack"],code=cfg["code"],
               receipt=pin(cfg),method=method,initial=cfg["controls"]["direct"]["params"],charge=0,
               preparation_ms=round(1000*read(d/"prepare.json")["seconds"]),
               **{k:pin(v)for k,v in data.items()})]
    return data


def report(h):
    table={k:[]for k in public.RAW}
    for i in (1,2,3):
        d=h/fit.ROOT/str(i)
        assert d.resolve()==d
        if not (completed(d)or completed(d/"shared")):continue
        for k,v in collect(h,i).items():table[k].extend(v)
    assert table["runs"]
    table.update(public.analyse(table))
    for k,v in table.items():
        step=480 if k=="lines"else 1024
        for j in range(0,len(v),step):
            output(f"tack_{k}_{j//step+1:03d}.csv",v[j:j+step])
        assert list(public.rows(k,"tack"))==v,k
    public.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
