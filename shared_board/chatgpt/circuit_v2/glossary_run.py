"""GLOSSARY. Replay earlier lexical courses on the same electrical input. No fitting."""
from pathlib import Path
import sys,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import glossary_cases as cases
import subtext_fit as known
import midpoint_cpu as ref
from midpoint_cell import Reader, Prefix, ATOL
from midpoint_report import artifacts, stamp
from midpoint_material import (source,pack,torch,setup,read,save,identity,sha,pin,fingerprint,obtain)
from midpoint_run import choose,STEPS
from loom_counts import rows

STAMP=("75970aaec4961a2a6f98ea6425614aab920b438ba74f95dfd12359e9f32d632c",
       "8c831ad4ba01da45cae12cee3e89c936f5920cde62b22a43bd06783074588bb2",
       "84f464d272097ce8b54e31be19acc9cd7587913b2db33b3962245ee67e33627d")
ROOT="v2glossary29"


def folder(h,i):
    assert h.resolve()==h and h.is_dir() and i in (1,2,3)
    d=h/ROOT/str(i)
    assert d.resolve()==d and all(not (q/".git").exists() for q in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(d,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(d).free>17*2**30
    assert sum(p.stat().st_size for p in d.iterdir() if p.is_file())<128*2**20


def course(h,i):
    d,meta,control,exam,_=stamp(h,i)
    assert STAMP[i-1]==pin(cases.audit(i))
    prior=read(known.base.place(h,i)/"material.json")
    assert all(meta[k]==prior["cfg"][k] for k in ("basis","actor","package"))
    contents=obtain(d,"provider",meta)
    base=Prefix(contents)
    sensor=Reader(i,base,contents,"fixed").requires_grad_(False).eval()
    ck,_,_,record,_=artifacts(h,i,"fixed",meta,control)
    assert pin(record)==exam["proof"]["trained"]["fixed"]
    sensor.head.load_state_dict(ck[STEPS]["head"],strict=True)
    check=exam["proof"]["trials"]["fixed"]
    assert fingerprint(sensor.state_dict())==check["model"]
    models={"fixed":sensor.head}
    hashes={"fixed":record["mark"]["file"]}
    for a in known.ALL:
        m,log=known.load(h,i,a)
        assert log["cfg"]["initial"]==meta["head"] and log["cfg"]["extract"]==pin(prior)
        assert log["replay"]==10 and m.training is False
        hashes[a]=log["mark"]["file"]
        models[a]=m
    assert tuple(models)==cases.ARMS
    for n,arms,tag in (("midpoint",("fixed",),"final"),("duologue",("equal",),"file"),
                       ("subtext",known.TRAIN,"file")):
        recorded={r["arm"]:r[tag] for r in rows("fits",n) if r["seed"]==i}
        for a in arms:assert recorded[a]==hashes[a]
    cfg=dict(seed=i,package=meta["package"],actor=meta["actor"],source=pin(meta),exam=exam["stamp"],
             engine=str(torch.__version__),test=STAMP[i-1],scripts=code(),files=hashes,
             models={a:fingerprint(m.state_dict()) for a,m in models.items()})
    return cfg,check,base,sensor,models


def code():
    return dict(main=sha(Path(__file__)),lessons=sha(Path(cases.__file__)),parent=pin(known.code()),
                initial=sha(Path(ref.__file__)),course=sha(Path(cases.base.__file__)))


def recall(d,phase):
    assert phase in ("exam","repeat")
    x=read(d/(phase+".json"))
    assert x["digest"]==pin(x["proof"]) and x["proof"]["cfg"]["scripts"]==code()
    return x


def stream(base,sensor,models,packet,step,tick):
    # Group into 32 as for MIDPOINT. No cross-example state.
    index=packet["index"].reshape(-1,32)
    batches=[None]*len(index)
    for j in list(range(len(index)))[::step]:
        take=index[j]
        ids=packet["ids"][take]
        obs=sensor.features(base(ids),ids.eq(0).unsqueeze(-1),packet["site"][take],packet["body"][take])
        decisions={a:choose(m(obs)[0]) for a,m in models.items()}
        batches[j]=(fingerprint(obs[0]),decisions)
        if j%16==0:tick()
    group={}
    for a in models:
        y=torch.cat([q[a] for _,q in batches],0)
        group[a]=y.view(len(cases.KEYS),24,4,3).transpose(1,2).contiguous().tolist()
    return pin([k for k,z in batches]),group


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("exam","repeat")
    start=time.monotonic()
    d=folder(h,i)
    tick=lambda:guard(d,start)
    tick()
    dst=d/(phase+".json")
    assert dst.resolve()==dst
    rev=phase=="repeat"
    step=-1 if rev else 1
    cfg,check,base,sensor,models=course(h,i)
    if dst.exists():
        out=recall(d,phase)
        assert out["proof"]["cfg"]==cfg
        if rev:assert out["proof"]==recall(d,"exam")["proof"]
        return
    actor,seal=source.load(h,i,"joint")
    assert identity(actor)==cfg["actor"] and seal["sha"]==cfg["package"]
    bank=d/"inputs.pt"
    assert bank.resolve()==bank
    if not bank.exists():
        assert not rev
        inputs={p:pack(actor.author,cases.lines(p)) for p in cases.PANELS}
        save(bank,inputs)
    data=torch.load(bank,map_location="cpu",weights_only=True)
    assert list(data)==list(cases.PANELS)
    assert identity(actor)==cfg["actor"]
    assert all(data[p]["text"]==pin(cases.lines(p)) for p in data)
    del actor
    cuts=fingerprint((base.state_dict(),sensor.state_dict()))
    tick()
    result={}
    for p in cases.PANELS[::step]:
        before=time.monotonic()
        digest,table=stream(base,sensor,models,data[p],step,tick)
        if p=="request":
            y=torch.tensor(table["fixed"])
            ref_y=torch.tensor(check["choices"][p])
            delta=int((y[...,1:]-ref_y[...,1:]).abs().max())
            different=int((y[...,0]!=ref_y[...,0]).sum())
            assert delta<=round(1.e6*ATOL) and not different,(delta,different)
        result[p]=dict(input=fingerprint(data[p]),features=digest,choices=table)
        print("GLOSSARY",i,phase,p,round(time.monotonic()-before,1),flush=True)
    assert cuts==fingerprint((base.state_dict(),sensor.state_dict()))
    assert all(fingerprint(m.state_dict())==cfg["models"][a] for a,m in models.items())
    proof=dict(cfg=cfg,bank=sha(bank),delta=delta,wrong=different,
               panels={p:result[p] for p in cases.PANELS})
    tick()
    if rev:assert proof==recall(d,"exam")["proof"]
    save(dst,dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-start))
    assert proof==recall(d,phase)["proof"]
    tick()
    print("GLOSSARY",i,phase,pin(proof),delta,different,round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
