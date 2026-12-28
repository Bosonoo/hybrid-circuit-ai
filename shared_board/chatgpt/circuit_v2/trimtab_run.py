"""TRIMTAB. Replay controls before crossing single-family effects."""
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sailloft_run as old
import trimtab_cell as cell
import trimtab_fit as study
import drydock_cell as base
import bulkhead_fit as train
import drydock_run as earlier
from trimtab_cell import torch,PRIOR,MODES,ARMS
from sailloft_run import (TRIALS,SCENES,pa,sha,pin,read,save,order,deck,course,cargo,fingerprint,rows)
ROOT=study.ROOT


def code():
    return dict(extra=pin(study.files()),parent=pin(earlier.code()),cell=sha(Path(cell.__file__)),run=sha(Path(__file__)))


@contextmanager
def selected(engine,modes):
    frozen=(old.cell,old.MODES)
    try:
        with patch.object(old,"cell",engine),patch.object(old,"MODES",modes):yield
    finally:assert (old.cell,old.MODES)==frozen


def reference(h,i):
    d=earlier.place(h,i)
    x,y=(read(d/(p+".json"))for p in ("exam","repeat"))
    r,=[v for v in rows("runs","drydock")if v["seed"]==i]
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



def systems(stack,controls,adjusted):
    assert study.lock(adjusted)==study.lock(stack[0])
    charge=controls["words"]
    return [(stack,base.System(charge),PRIOR),
            ((*stack[:-1],adjusted),cell.System(charge,cell.original(stack[0])),ARMS)]


def compare(layers,head,control,key,orig,tasks,reverse):
    name,j=key
    check=key in TRIALS
    values={}if check else {"cases":{},"activity":{}}
    for stack,engine,modes in order(layers,reverse):
        with selected(engine,modes):
            if check:
                p=old.state(stack,head,name,j,reverse)
                assert set(p)==set(modes)
                values.update(p)
            else:
                item=old.visit(stack,deck()[j:j+12],name,control[key],reverse)
                for k in values:
                    assert set(item[k])==set(modes)
                    values[k].update(item[k])
    if check:
        ref=orig["relations"][TRIALS.index(key)]
        assert all(values[m]==ref[m]for m in PRIOR)
    else:
        ref=orig["data"][tasks.index(key)]
        assert all(values[k][m]==ref[k][m]for k in values for m in PRIOR)
    return values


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
    adjust,_,trained=study.load(h,i,"keep",stack[0])
    layers=systems(stack,controls,adjust)
    def differences(f):
        count=elements=0
        for name,b in stack[0].named_parameters():
            other=f.get_parameter(name)
            count+=int(not torch.equal(b,other))
            elements+=int(b.ne(other).sum())
        return count,elements
    tensors,elements=differences(stack[4])
    local,changed=differences(adjust)
    assert tensors==22 and 0<local<=10 and 0<changed<=1617
    cfg=dict(orig["cfg"],code=code(),prior=pin(orig),gates=tag,
             tensors=tensors,elements=elements,adjust_tensors=local,changed=changed,
             adjusted=fingerprint(adjust.state_dict()),course=pin(trained["cfg"]))
    path=p/(phase+".json")
    if path.exists():
        r=read(path)
        assert r["proof"]["cfg"]==cfg and pin(r["proof"])==r["stamp"]
        if reverse:assert r["proof"]==read(p/"exam.json")["proof"]
        return
    tasks=[(c,j)for c in SCENES for j in range(48,96,12)]
    checks={};data={}
    models=[*stack[:2],*stack[3:],head,adjust]
    start=fingerprint(tuple(r.state_dict()for r in models))
    for key in order(TRIALS+tasks,reverse):
        results=checks if key in TRIALS else data
        results[key]=compare(layers,head,control,key,orig,tasks,reverse)
        if not (len(checks)+len(data))%20:
            guard(h,t)
            print("TRIMTAB",i,phase,len(checks),len(data),round(time.monotonic()-t,1),flush=True)
    assert start==fingerprint(tuple(r.state_dict()for r in models))and cfg["code"]==code()
    assert tag==fingerprint({a:c.state_dict()for a,c in controls.items()})
    proof=dict(cfg=cfg,relations=[checks[k]for k in TRIALS],data=[data[k]for k in tasks])
    if reverse:assert proof==read(p/"exam.json")["proof"]
    guard(h,t)
    save(path,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-t))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    pa.fit.setup()
    assert course.manifest()=="3e9ca9c4971b4f51914b534dce8fee1a31bc671979565bd09e5210bb1fbb7cf7"
    for v in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
