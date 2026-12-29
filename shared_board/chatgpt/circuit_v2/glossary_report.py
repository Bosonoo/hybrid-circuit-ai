"""GLOSSARY. Export the choices and hashes from matched, restarted frozen tests."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import glossary_counts as public
from glossary_run import ROOT,STAMP,course,pin,sha,rows,folder,setup,recall,cases
from midpoint_counts import masks
from report import output


def collect(h,i):
    d=folder(h,i)
    first,again=[recall(d,p) for p in ("exam","repeat")]
    proof=first["proof"]
    cfg,_,_,_,_=course(h,i)
    assert proof==again["proof"] and proof["cfg"]==cfg
    assert proof["bank"]==sha(d/"inputs.pt")
    assert cfg["test"]==STAMP[i-1]
    assert max(first["seconds"],again["seconds"])<3600
    models,items=[],[]
    for a in cases.ARMS:
        logs=[]
        for p in cases.PANELS:
            part=proof["panels"][p]
            for j,y in enumerate(part["choices"][a]):
                parts={f"p{n}_{k}_{v}":entry for n,row in enumerate(y)
                       for k,three in enumerate(row) for v,entry in enumerate(three)}
                logs.append(dict(seed=i,arm=a,panel=p,index=j,text=pin(cases.block(p,j)),
                                 readout=pin(y),**masks(y),**parts))
        models.append(dict(seed=i,arm=a,file=cfg["files"][a],weights=cfg["models"][a],inputs=pin(logs)))
        items.extend(logs)
    results=dict(seed=i,design=cfg["test"],model=cfg["actor"],package=cfg["package"],reader=cfg["source"],
                 writer=cfg["exam"],packet=proof["bank"],config=pin(cfg),code=pin(cfg["scripts"]),
                 ms=round(1000*first["seconds"]),repeat_ms=round(1000*again["seconds"]),charge=0,
                 digest=first["digest"],gaps=proof["delta"],wrong=proof["wrong"],models=pin(models),
                 items=pin(items),**{p:proof["panels"][p]["features"] for p in cases.PANELS})
    return dict(runs=[results],models=models,items=items)


def report(h):
    out={k:[] for k in public.RAW}
    for i in (1,2,3):
        if (h/ROOT/str(i)/"repeat.json").is_file():
            for k,v in collect(h,i).items():out[k].extend(v)
    assert out["runs"]
    out.update(public.total(**out))
    for k,v in out.items():
        n=240 if k=="items" else 720
        for j in range(0,len(v),n):output(f"glossary_{k}_{j//n+1:03d}.csv",v[j:j+n])
        assert v==list(rows(k,"glossary"))
    public.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
