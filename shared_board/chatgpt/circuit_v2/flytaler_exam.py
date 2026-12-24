"""FLYTALER. One live reader and holder, crossed only by the examiner."""
from pathlib import Path
import time,json,sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flytale_exam as old
import flytaler_run as train
from flytaler_run import seal,lib,c,d

MODES=("hard","cross")


def code():
    return dict(reader=train.code(),exam=seal(Path(__file__).read_bytes()),earlier=old.fingerprint())


def site(h,i,a,arm):
    assert i in (1,2,3)and arm in d.ARMS and a in c.OWN
    return h/f"v2flytaler{i}"/arm/a


def read(h,i,a):
    p=old.site(h,i,a)
    x,y=[json.loads((p/(name+".json")).read_bytes())["proof"]for name in ("exam","replay")]
    assert x==y and x["seed"]==i and x["arm"]==a and x["code"]==old.fingerprint()
    return x,seal((p/"replay.json").read_bytes())


@torch.no_grad()
def check(h,i):
    old.check(i)
    assert d.PANEL[:-4]==old.d.PANELS
    for n in d.PANEL:
        x,w,y,e,p=next(d.blocks(n))
        assert e.shape==y.shape==p.shape and torch.equal(p[:-1],e[:-1]) and (p[-1]<e[-1]).all()
        assert (x[e[-1],torch.arange(x.size(1))]==0).all()
        if n in d.FRESH:
            for k in c.READERS:
                m,_=train.load(h,i,k,"plain")
                a,b=m.flow(x)
                alt=x.clone()
                alt[old.CUT:]=0
                u,v=m.flow(alt)
                assert torch.equal(a[:old.CUT],u[:old.CUT])and torch.equal(b[:old.CUT],v[:old.CUT])
    print("FLYTALER",i,"causal reader, timing and legacy labels OK",flush=True)


@torch.no_grad()
def run(h,i,a,arm,again):
    start=time.monotonic()
    root=site(h,i,a,arm)
    root.mkdir(parents=True,exist_ok=True)
    parent,source=read(h,i,a)
    relay,frozen,ref=old.history.load(h,i,a)
    models={k:train.load(h,i,k,arm)for k in c.READERS}
    assert parent["relay"]==frozen["last"]and parent["ref"]==ref
    readers={k:v[1]["last"]for k,v in models.items()}
    assert parent["readers"]=={k:v[1].get("parent",v[1]["last"])for k,v in models.items()}
    path=root/"exam.json"
    assert path.exists()==again and not(root/"replay.json").exists()
    proof=dict(seed=i,arm=a,course=arm,code=code(),readers=readers,source=source,relay=frozen["last"],
               views={})
    if again:initial=json.loads(path.read_bytes())["proof"]
    # Reuse original scores only for the untouched reader on untouched panels.
    panels=d.FRESH if arm=="plain"else d.PANEL
    for n in (panels[::-1]if again else panels):
        results={k:[]for k in MODES}
        for j,obs in enumerate(d.blocks(n)):
            for mode in (MODES[::-1]if again else MODES):
                name=c.OWN[a]
                if mode=="cross":name="rc"if name=="gru"else"gru"
                at=root/(mode+".npy")if j==0 and n==("fresh"if arm=="plain"else"contrast")else None
                record=old.block(obs,models[name][0],relay,mode,at,again)
                if n not in d.FRESH:
                    p=parent["views"][n+"_"+mode][j]
                    assert all(record[k]==p[k] for k in ("judge","seen","length","events"))
                results[mode].append(record)
        for k,v in results.items():
            key=n+"_"+k
            if again:assert initial["views"][key]==v,key
            proof["views"][key]=v
    assert lib.digest(relay)==frozen["last"]and proof["code"]==code()
    assert all(lib.digest(m[0])==readers[k]for k,m in models.items())
    if again:assert proof==initial
    lib.save(root/"replay.json"if again else path,dict(proof=proof,seconds=time.monotonic()-start))
    print("FLYTALER",i,a,arm,"replay"if again else"exam",round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home,i,a=Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    if a=="check":check(home,i)
    else:
        mode=sys.argv[5]
        assert mode in ("exam","replay")
        run(home,i,a,sys.argv[4],mode=="replay")
