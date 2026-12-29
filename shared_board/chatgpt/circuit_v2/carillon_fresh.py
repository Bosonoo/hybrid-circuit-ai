"""Complete CARILLON's withheld speaker panel alongside the original earlier-panel receipts."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carillon_run as primary
from carillon_run import (cases,fit,folder,guard,torch,reader,source,identity,pack,check,stream,
                          fingerprint,sha,pin,read,save,setup,controls,data)

PANELS=("carillon",)
assert (*primary.PANELS,*PANELS)==cases.PANELS
prompts=cases.prompts


def readpart(d,phase):
    assert phase in ("exam","repeat")
    x=read(d/("fresh_"+phase+".json"))
    assert x["digest"]==pin(x["proof"])and x["proof"]["fresh_code"]==sha(Path(__file__))
    return x


def recall(d,phase):
    first=primary.recall(d,phase)
    second=readpart(d,phase)
    old,new=first["proof"],second["proof"]
    assert old["config"]==new["config"]and old["observer"]==new["observer"]
    assert new["first"]==first["digest"]
    result=dict(config=old["config"],observer=old["observer"],fresh_code=new["fresh_code"],
                previous=first["digest"],extra=second["digest"])
    for name in ("direct","panels"):
        assert set(old[name])==set(primary.PANELS)and set(new[name])==set(PANELS)
        result[name]={**old[name],**new[name]}
    assert first["seconds"]+second["seconds"]<7200
    return dict(digest=pin(result),proof=result,seconds=first["seconds"]+second["seconds"])


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("exam","repeat")
    d=folder(h,i)
    clock=time.monotonic()
    guard(d,clock,8*2**20)
    rev=phase=="repeat"
    order=-1 if rev else 1
    config,models=controls(h,i)
    first=primary.recall(d,phase)
    earlier=first["proof"]
    assert earlier["config"]==config and first["seconds"]<7200
    assert earlier==primary.recall(d,"exam")["proof"]
    dst=d/("fresh_"+phase+".json")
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
        proof[p]=stream(p,inputs[p],models,prefix,sensor,order,lambda:guard(d,clock))
        assert p=="carillon"
        print("CARILLON",i,phase,p,round(time.monotonic()-begin,1),flush=True)
    assert before==fingerprint((prefix.state_dict(),sensor.state_dict()))
    assert all(config["models"][a]["weights"]==fingerprint(m.state_dict()) for a,m in models.items())
    results=dict(config=config,observer=before,fresh_code=sha(Path(__file__)),first=first["digest"],
                 direct={p:direct[p]for p in PANELS},
                 panels={p:proof[p]for p in PANELS})
    if rev:assert results==readpart(d,"exam")["proof"]
    guard(d,clock,8*2**20)
    assert first["seconds"]+time.monotonic()-clock<7200
    save(dst,dict(proof=results,digest=pin(results),seconds=time.monotonic()-clock))
    assert readpart(d,phase)["proof"]==results
    combined=recall(d,phase)
    if rev:assert combined["proof"]==recall(d,"exam")["proof"]
    guard(d,clock)
    print("CARILLON fresh",i,phase,combined["digest"],round(time.monotonic()-clock,1),flush=True)


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
