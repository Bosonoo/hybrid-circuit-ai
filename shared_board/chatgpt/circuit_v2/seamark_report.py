"""Numerical record for SEAMARK. Do not export visit text or keys."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seamark_counts as public
from seamark_run import ROOT,cases,folder,verified,cfg,pin,setup,source
from report import output


def export(h,i):
    d=folder(h,i)
    header=cfg(h,i)
    result={n:[]for n in public.RAW[1:]}
    for j,case in enumerate(cases.key(i)):
        a,b=[verified(d,j,mode,header)for mode in ("exam","repeat")]
        proof=a["proof"]
        assert proof==b["proof"]
        for p in ("early","late"):
            assert proof[p]==source(h,i,case[p],header)[1]
        stamp={}
        for name in ("notes","direct","choices"):
            data=[dict(seed=i,j=j,**u)for u in proof[name]]
            stamp[name]=pin(data)
            result[name].extend(data)
        result["visits"].append(dict(seed=i,j=j,design=proof["design"],early=proof["early"],late=proof["late"],
                    banks=proof["banks"],exam=a["digest"],repeat=b["digest"],ms=round(a["seconds"]*1000),
                    again=round(b["seconds"]*1000),**stamp))
    model=dict(seed=i,package=header["package"],design=header["study"],code=header["sources"],
               header=pin(header),charge=0,**{k:pin(v)for k,v in result.items()})
    return dict(runs=[model],**result)


def report(h):
    table={k:[]for k in public.RAW}
    for i in (1,2,3):
        d=h/ROOT/str(i)
        assert d.resolve()==d
        if not all((d/f"repeat_{j}.json").is_file()for j in range(cases.N)):continue
        for k,v in export(h,i).items():table[k].extend(v)
    assert table["runs"]
    table.update(public.total(table))
    for k,v in table.items():
        for j in range(0,len(v),512):output(f"seamark_{k}_{j//512+1:03d}.csv",v[j:j+512])
    public.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
