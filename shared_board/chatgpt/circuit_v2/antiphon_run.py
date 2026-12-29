"""ANTIPHON. Verify earlier decisions and resolve both common and standalone prompts."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import antiphon_fit as fit
import antiphon_material as data
from antiphon_material import (torch,folder,guard,ref,cases,origin,reader,pack,source,identity,
                       fingerprint,sha,pin,read,save,setup)
from stencil_run import stream,check,choose
from antiphon_cases import TESTS as PANELS,prompts


def code():
    return dict(fit=pin(fit.code()),exam=sha(Path(__file__)))


def controls(h,i):
    cfg=origin(h,i)
    models={}
    files={}
    for a in cases.ARMS:
        model,note=fit.load(h,i,a,cfg)
        assert not model.training and not any(p.requires_grad for p in model.parameters())
        models[a]=model
        files[a]=dict(file=note["receipts"]["1024"]["file"],
                      weights=fingerprint(model.state_dict()),receipt=pin(note))
    assert len({r["weights"]for r in files.values()})==4
    return dict(cfg=cfg,code=code(),models=files),models


def recall(d,phase):
    assert phase in ("exam","repeat")
    x=read(d/(phase+".json"))
    assert x["digest"]==pin(x["proof"]) and x["proof"]["config"]["code"]==code()
    return x


def previous(h,i,config):
    x=data.reference.recall(data.original.folder(h,i),"exam")
    p=x["proof"]
    assert x["digest"]==config["cfg"]["proof"]
    assert config["models"]["choice"]==p["config"]["models"]["choice"]
    return p


def verify_reference(old,new):
    for name in ("input","features"):assert old[name]==new[name]
    for name in ("choices","logs"):assert old[name]["choice"]==new[name]["choice"]


def short(packet,models,prefix,sensor):
    assert torch.equal(packet["index"],torch.arange(32))
    obs=data.observations(prefix,sensor,packet,packet["index"])
    assert obs[0].size(-1)==136 and not obs[0][:,:,39].count_nonzero()
    y={a:m(obs)[0]for a,m in models.items()}
    return dict(features=pin([fingerprint(obs[0])]),input=fingerprint(packet),
            choices={a:choose(v).tolist()for a,v in y.items()},
            logs={a:(v*1.e6).round().long().tolist()for a,v in y.items()})


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("exam","repeat")
    d=folder(h,i)
    clock=time.monotonic()
    guard(d,clock,64*2**20)
    rev=phase=="repeat"
    order=-1 if rev else 1
    config,models=controls(h,i)
    earlier=previous(h,i,config)
    dst=d/(phase+".json")
    assert dst.resolve()==dst
    if dst.exists():
        saved=recall(d,phase)["proof"]
        assert saved["config"]==config
        if rev:assert saved==recall(d,"exam")["proof"]
        return
    prefix,sensor=reader(h,i,data.base(config['cfg']))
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
    assert earlier["observer"]==before
    for p in PANELS[::order]:
        begin=time.monotonic()
        if p=="plain":
            proof[p]=short(inputs[p],models,prefix,sensor)
        else:
            proof[p]=stream(p,inputs[p],models,prefix,sensor,order,lambda:guard(d,clock))
            if p!="swivel":verify_reference(earlier["panels"][p],proof[p])
        print("ANTIPHON",i,phase,p,round(time.monotonic()-begin,1),flush=True)
    assert before==fingerprint((prefix.state_dict(),sensor.state_dict()))
    assert all(config["models"][a]["weights"]==fingerprint(m.state_dict()) for a,m in models.items())
    results=dict(config=config,observer=before,direct={p:direct[p]for p in PANELS},
                 panels={p:proof[p]for p in PANELS})
    if rev:assert results==recall(d,"exam")["proof"]
    guard(d,clock,16*2**20)
    save(dst,dict(proof=results,digest=pin(results),seconds=time.monotonic()-clock))
    assert recall(d,phase)["proof"]==results
    guard(d,clock)
    print("ANTIPHON",i,phase,pin(results),round(time.monotonic()-clock,1),flush=True)


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
