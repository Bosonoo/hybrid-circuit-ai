"""Export numerical comparisons, checksums, and costs. All actual writing stays private."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fairway_counts as public
from fairway_run import stamp,pin,checked,setup,ROOT,N,CHECK,PANELS,ARMS,path,cell
from report import output


def events(i,n,v):
    out=[]
    for p in PANELS:
        for k,slot in enumerate(v["panels"][p]):
            for a in ARMS:
                r=slot[a]
                assert set(r["stats"])==set(public.STATS)
                logs={"cw_"+key:value for key,value in r["stats"].items()}
                seq={"cw_"+key:r[key]for key in ("letters","proposed","diff","attempt")}
                x=dict(seed=i,n=n,arm=a,panel=p,idx=k,**r["read"],**logs,**seq)
                assert public.pack(x)==r
                out.append(x)
    return out


def collect(h,i,d):
    meta,_,refs=stamp(h,i)
    assert ARMS==public.ARMS
    cases=[]
    lines=[]
    for n in range(N):
        a,b=(checked(d,meta,n,stage)for stage in ("exam","repeat"))
        baseline=checked(d,meta,n,"check")if n in CHECK else None
        assert b["proof"]==a["proof"]
        v=a["proof"]
        assert v["states"]==refs[n]["state"] and v["reference"]==refs[n]["receipt"]
        x=events(i,n,v)
        lines.extend(x)
        cases.append(dict(seed=i,n=n,states=v["states"],lines=pin(x),reference=v["reference"],
                    exam=a["digest"],repeat=b["digest"],check=baseline["digest"]if baseline else "none",
                    ms=round(a["seconds"]*1000),again=round(b["seconds"]*1000),
                    serial=round(baseline["seconds"]*1000)if baseline else 0,
                    **a["cost"],backward=pin(b["cost"])))
    summary=dict(**meta,receipt=pin(meta),charge=0,lines=pin(lines),cases=pin(cases))
    return dict(runs=[summary],lines=lines,cases=cases)


def report(h):
    data={k:[]for k in public.RAW}
    for i in (1,2,3):
        d=h/ROOT/str(i)
        assert d.resolve()==d
        if d.is_dir()and all(path(d,n,"repeat").is_file()for n in range(N)):
            for k,v in collect(h,i,d).items():data[k].extend(v)
    data.update(public.analyse(data))
    for k,v in data.items():
        for j in range(0,len(v),720):
            output(f"fairway_{k}_{j//720+1:03d}.csv",v[j:j+720])
    public.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
