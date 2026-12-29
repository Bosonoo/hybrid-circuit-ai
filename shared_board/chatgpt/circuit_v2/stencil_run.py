"""STENCIL. Fresh decisions on full instructions and on the active comparison alone."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stencil_fit as fit
from stencil_material import (torch,folder,guard,ref,cases,observations,ATOL,origin,reader,pack,source,identity,
                       fingerprint,sha,pin,read,save,setup)
from midpoint_run import choose

PANELS=(*cases.PANELS,"solo")


def code():
    return dict(fit=pin(fit.code()),exam=sha(Path(__file__)),choices=sha(Path(sys.modules[choose.__module__].__file__)))


def controls(h,i):
    cfg=origin(h,i)
    models={}
    files={}
    for a in cases.ARMS:
        model,record=fit.load(h,i,a,cfg)
        assert not model.training and not any(p.requires_grad for p in model.parameters())
        models[a]=model
        files[a]=dict(file=record["mark"]["file"] if a=="parent" else record["receipts"]["1024"]["file"],
                      weights=fingerprint(model.state_dict()),receipt=pin(record))
    assert len({r["weights"]for r in files.values()})==5
    return dict(cfg=cfg,code=code(),models=files),models


def prompts(p):return cases.solo() if p=="solo" else cases.lines(p)


def recall(d,phase):
    assert phase in ("exam","repeat")
    x=read(d/(phase+".json"))
    assert x["digest"]==pin(x["proof"]) and x["proof"]["config"]["code"]==code()
    return x


def check(sensor,prefix,author,items,packet,models):
    original,n,padded=ref.observe.extract(author,sensor.project,items[:32])
    ref.observe.verify(author,sensor.project,items[:32],original,n,padded)
    x,v=original
    y,_,valid=observations(prefix,sensor,packet,packet["index"][:32])
    width=x.size(1)
    assert torch.equal(v,valid[:,:width]) and not valid[:,width:].any()
    delta=float((x-y[:,:width]).abs().max())
    assert delta<=ATOL
    worst=0.
    for m in models.values():
        local=m((x,None,v))[0]
        common=m((y,None,valid))[0]
        assert torch.equal(local.argmax(1),common.argmax(1))
        gap=float((local-common).abs().max())
        assert gap<.01
        worst=max(worst,gap)
    return dict(gap=delta,logit=worst,words=int(v.sum()),sample=pin(items[:32]))


def stream(p,packet,models,prefix,sensor,order,watch):
    batches=list(packet["index"].split(32))
    rows=[None]*len(batches)
    for j in list(range(len(batches)))[::order]:
        obs=observations(prefix,sensor,packet,batches[j])
        assert obs[0].size(-1)==136 and not obs[0][:,:,39].count_nonzero()
        y={a:m(obs)[0]for a,m in models.items()}
        rows[j]=(fingerprint(obs[0]),{a:choose(v) for a,v in y.items()},
                 {a:(v*1.e6).round().long() for a,v in y.items()})
        if j%16==0:watch()
    def decode(a,field):
        z=torch.cat([q[field][a]for q in rows],0)
        if p=="solo":
            assert len(z)==48
            return z.tolist()
        return z.view(24,24,4,-1).transpose(1,2).contiguous().tolist()
    return dict(features=pin([x[0] for x in rows]),input=fingerprint(packet),
            choices={a:decode(a,1)for a in models},logs={a:decode(a,2)for a in models})


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("exam","repeat")
    d=folder(h,i)
    clock=time.monotonic()
    guard(d,clock,80*2**20)
    rev=phase=="repeat"
    order=-1 if rev else 1
    config,models=controls(h,i)
    dst=d/(phase+".json")
    assert dst.resolve()==dst
    if dst.exists():
        saved=recall(d,phase)["proof"]
        assert saved["config"]==config
        if rev:assert saved==recall(d,"exam")["proof"]
        return
    prefix,sensor=reader(h,i,config["cfg"])
    actor,receipt=source.load(h,i,"joint")
    assert identity(actor)==config["cfg"]["actor"] and receipt["sha"]==config["cfg"]["file"]
    inputs={}
    direct={}
    for p in PANELS[::order]:
        items=prompts(p)
        inputs[p]=pack(actor.author,items)
        direct[p]=check(sensor,prefix,actor.author,items,inputs[p],models)
        assert pin(items)==inputs[p]["text"]
        guard(d,clock)
    assert identity(actor)==config["cfg"]["actor"]
    del actor
    proof={}
    before=fingerprint((prefix.state_dict(),sensor.state_dict()))
    for p in PANELS[::order]:
        begin=time.monotonic()
        proof[p]=stream(p,inputs[p],models,prefix,sensor,order,lambda:guard(d,clock))
        print("STENCIL",i,phase,p,round(time.monotonic()-begin,1),flush=True)
    assert before==fingerprint((prefix.state_dict(),sensor.state_dict()))
    assert all(config["models"][a]["weights"]==fingerprint(m.state_dict()) for a,m in models.items())
    results=dict(config=config,observer=before,direct={p:direct[p]for p in PANELS},
                 panels={p:proof[p]for p in PANELS})
    if rev:assert results==recall(d,"exam")["proof"]
    guard(d,clock,16*2**20)
    save(dst,dict(proof=results,digest=pin(results),seconds=time.monotonic()-clock))
    assert recall(d,phase)["proof"]==results
    guard(d,clock)
    print("STENCIL",i,phase,pin(results),round(time.monotonic()-clock,1),flush=True)


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
