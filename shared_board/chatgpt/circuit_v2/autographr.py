"""AUTOGRAPHR. One deterministic endpoint interpolation. No teacher at inference."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import autograph_play as first
from autograph_play import (training,torch,code,RESTART,PANELS,OLD,PARENTS,COURSES,
                  paper,signature,store,sample,play,finalize,conf,digest,checksum,
                  read,NOTES,N,LEVELS)

MIX=.5


def folder(h,a,i,k):
    return h/("v2autographhalf"+k+a+str(i))


def update(body,teacher):
    # Both source models are frozen and live on CPU. Never modify a stored file.
    own,other=body.state_dict(),teacher.state_dict()
    assert tuple(own)==tuple(other)
    seen=set()
    total=changed=0
    for key,x in own.items():
        y=other[key]
        assert (x.dtype,x.shape)==(y.dtype,y.shape) and x.device.type==y.device.type=="cpu"
        if not x.numel():
            continue
        ptr=x.untyped_storage().data_ptr(),x.storage_offset(),tuple(x.size()),tuple(x.stride())
        if ptr in seen:
            continue
        seen.add(ptr)
        if not x.is_floating_point():
            assert torch.equal(x,y)
            continue
        assert x.dtype==torch.float32 and x.data_ptr()!=y.data_ptr()
        assert torch.equal(torch.lerp(x,y,0.),x) and torch.equal(torch.lerp(x,y,1.),y)
        total+=x.numel()
        changed+=int((x!=y).sum())
        x.lerp_(y,MIX)
        assert torch.isfinite(x).all()
    assert changed>0 and changed<=total
    return total,changed


def inherited(h,a,i,k):
    assert k in COURSES
    r,port,info=first.inherited(h,a,i,k)
    n,_,old=first.inherited(h,a,i,"fade")
    assert info["count"]==old["count"] and info["origin"]==old["sha256"]
    assert checksum(r.net)==info["sha256"] and checksum(n.net)==old["sha256"]
    # In-place in the disposable parent only. Record an independent digest
    # of the resulting deployment model, then discard the temporary source.
    total,changed=update(n.net,r.net)
    assert checksum(r.net)==info["sha256"]
    del r
    body=checksum(n.net)
    assert body not in (old["sha256"],info["sha256"])
    port.audit(n)
    return n,port,dict(info,sha256=body,full=info["sha256"],total=total,changed=changed)


def settings(h,a,i,k,source):
    base=first.settings(h,a,i,k,source)
    return dict(base,full=source["full"],alpha=MIX,
        arithmetic=source["total"],changed=source["changed"],implementation=digest(Path(__file__)),
        played=digest(Path(first.__file__)),base_configuration=training.source(h,a,i)[0]["configuration"])


@torch.inference_mode()
def run(h,a,i,k,mode):
    r,port,source=inherited(h,a,i,k)
    cfg=settings(h,a,i,k,source)
    p=folder(h,a,i,k)
    if mode=="openings":
        p.mkdir(exist_ok=True)
        if not (p/"settings.json").is_file():
            store(p/"settings.json",cfg)
    assert cfg==read(p/"settings.json")
    if mode=="restart":
        done=read(p/"result.json")
        assert done==finalize(p,cfg)
        checks={}
        for panel,d,example in RESTART:
            base,meta=paper(p,panel,cfg)
            t,m=play(r,port.mask,i,panel,(d,example))
            assert len(t)==len(m)==1
            q=str(d)
            assert t[q]=={k:base[q][k] for k in ("opening",*NOTES,example)}
            assert m[q]=={k:meta["trace"][q][k] for k in t[q]}
            checks[panel]=signature([t,m])
        status=dict(result=digest(p/"result.json"),restored=checks,
                    prompts=len(RESTART)*N,confirmed=len(RESTART)*N*(2+len(NOTES)))
        if not (p/"restart.json").exists():
            store(p/"restart.json",status)
        assert read(p/"restart.json")==status
        print(a,i,k,"replayed",status["confirmed"],flush=True)
        return
    for name in PANELS if mode=="openings" else OLD:
        result=sample(h,a,i,k,p,name,r,port.mask,cfg)
        print(a,i,k,name,*([result[u] for u in
            ("valid","immediate","later","item","edit","both_recall","both_whole","passed")]
            if name in PANELS else [result]),flush=True)
    if mode=="retention":
        done=finalize(p,cfg)
        if not (p/"result.json").exists():
            store(p/"result.json",done)
        assert done==read(p/"result.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h",type=Path)
    parser.add_argument("a",choices=PARENTS)
    parser.add_argument("i",type=int,choices=(1,2,3))
    parser.add_argument("k",choices=COURSES)
    parser.add_argument("mode",choices=(*LEVELS,"restart"))
    run(**vars(parser.parse_args()))
