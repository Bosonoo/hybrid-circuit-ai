"""DRYDOCK. Joint read and write. Verify state equivalence and independent controls."""
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sailloft_run as old
import drydock_cell as cell
import bulkhead_fit as train
import bulkhead_run as earlier
from drydock_cell import torch,PRIOR,MODES,READS
from sailloft_run import (TRIALS,SCENES,pa,sha,pin,read,save,order,deck,course,cargo,fingerprint,rows)
ROOT="v2drydock28"


def code():
    return dict(extra=pin(cell.recall.versions()),parent=pin(earlier.code()),cell=sha(Path(cell.__file__)),run=sha(Path(__file__)))


@contextmanager
def selected(controls):
    before=(old.cell,old.MODES)
    try:
        with patch.object(old,"cell",cell.System(controls["words"])),patch.object(old,"MODES",MODES):yield
    finally:assert (old.cell,old.MODES)==before


def reference(h,i):
    d=earlier.place(h,i)
    x,y=(read(d/(p+".json"))for p in ("exam","repeat"))
    r,=[v for v in rows("runs","bulkhead")if v["seed"]==i]
    z=x["proof"]
    assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]==r["exam"]
    assert sha(d/"repeat.json")==r["repeat"]and z["cfg"]["code"]==earlier.code()
    return z


def place(h,i):
    p=h/ROOT/str(i)
    assert h.resolve()==h and h.is_dir()and p==p.resolve()and i in (1,2,3)
    assert not any((q/".git").exists()for q in (p,*p.parents))
    return p


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2**31



def check(v):
    gold=v["cases"]["words"]
    for a in READS:
        item=v["cases"][a]
        assert all(item[k]==gold[k]for k in ("before","anchor","after","final","state"))
        assert v["activity"][a]==v["activity"]["words"]
        for x,y in zip(item["examples"],gold["examples"],strict=True):
            assert all(x[k]==y[k]for k in ("tool","bad","prompt","readable","address"))


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")
    t=time.monotonic()
    p=place(h,i)
    p.mkdir(exist_ok=True,parents=True)
    guard(h,t)
    reverse=phase=="repeat"
    orig=reference(h,i)
    stack,head,control,stats=old.source(h,out,i)
    assert all(orig["cfg"][k]==v for k,v in stats.items())
    packet={a:train.load(h,i,a)for a in train.ARMS}
    controls={a:t for a,(t,_)in packet.items()}
    assert all(e["cfg"]["reference"]==pin(stats)and e["cfg"]["reader"]==stats["receiver"]for _,e in packet.values())
    tag=fingerprint({a:c.state_dict()for a,c in controls.items()})
    assert tag==orig["cfg"]["gates"]
    cfg=dict(orig["cfg"],code=code(),prior=pin(orig),gates=tag)
    path=p/(phase+".json")
    if path.exists():
        r=read(path)
        assert r["proof"]["cfg"]==cfg and pin(r["proof"])==r["stamp"]
        if reverse:assert r["proof"]==read(p/"exam.json")["proof"]
        return
    tasks=[(c,j)for c in SCENES for j in range(48,96,12)]
    checks={};data={}
    models=[*stack[:2],*stack[3:],head]
    start=fingerprint(tuple(r.state_dict()for r in models))
    with selected(controls):
        for key in order(TRIALS+tasks,reverse):
            name,j=key
            if key in TRIALS:
                v=old.state(stack,head,name,j,reverse)
                ref=orig["relations"][TRIALS.index(key)]
                assert all(v[m]==ref[m]for m in PRIOR)
                assert all(v[a]==v["words"]for a in READS)
                checks[key]=v
            else:
                v=old.visit(stack,deck()[j:j+12],name,control[key],reverse)
                ref=orig["data"][tasks.index(key)]
                assert all(v[k][m]==ref[k][m]for k in ("cases","activity")for m in PRIOR)
                check(v)
                data[key]=v
            if not (len(checks)+len(data))%20:
                guard(h,t)
                print("DRYDOCK",i,phase,len(checks),len(data),round(time.monotonic()-t,1),flush=True)
    assert start==fingerprint(tuple(r.state_dict()for r in models))and cfg["code"]==code()
    assert tag==fingerprint({a:c.state_dict()for a,c in controls.items()})
    proof=dict(cfg=cfg,relations=[checks[k]for k in TRIALS],data=[data[k]for k in tasks])
    if reverse:assert proof==read(p/"exam.json")["proof"]
    guard(h,t)
    save(path,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-t))


if __name__=="__main__":
    pa.fit.setup()
    assert course.manifest()=="3e9ca9c4971b4f51914b534dce8fee1a31bc671979565bd09e5210bb1fbb7cf7"
    for v in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
