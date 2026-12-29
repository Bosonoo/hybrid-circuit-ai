"""Replay a balanced CPU slice directly inside the original twelve-layer author."""
from pathlib import Path
from contextlib import contextmanager
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from midpoint_report import artifacts, stamp
from midpoint_run import choose, STEPS, restore
from midpoint_material import (ARMS,PANELS,guard,setup,sha,pin,identity,fingerprint,course,
                               source,observe,torch,read,save,obtain)
from midpoint_cell import Prefix, ATOL
from loom_counts import rows
from report import output

@contextmanager
def placed(actor,values):
    module = actor.author.net.writer.base.layers[5]
    before = {k:p.detach().clone() for k,p in module.state_dict().items()}
    assert set(values)<=set(before)
    try:
        module.load_state_dict({**before,**values},strict=True)
        yield
    finally:
        module.load_state_dict(before,strict=True)


@torch.no_grad()
def verify(h,i):
    d,info,control,q,_ = stamp(h,i)
    path = d/"native.json"
    start = time.monotonic()
    guard(d,start)
    reader = pin(dict(source=q["stamp"],script=sha(Path(__file__))))
    if path.exists():
        v = read(path)
        assert v["cfg"]==reader and v["proof"]==pin(v["rows"])
        return v["rows"]
    actor,ref = source.load(h,i,"joint")
    assert ref["sha"]==info["package"] and identity(actor)==info["actor"]
    have = obtain(d,"provider",info)
    base = Prefix(have)
    results = []
    # Six presentations per branch on each deck. Same original weights outside layer six.
    for a in ARMS:
        branches = artifacts(h,i,a,info,control)[0]
        net = restore(i,base,have,{a:branches},(a,a,STEPS),"cpu")
        probe = q["proof"]["trials"][a]
        assert fingerprint(net.state_dict())==probe["model"]
        with placed(actor,branches[STEPS]["adapter"]):
            assert all(torch.equal(v,net.layer.state_dict()[k]) for k,v in
                       actor.author.net.writer.base.layers[5].state_dict().items())
            for p in PANELS:
                # Each of the two orders and each meaning appears six times per deck.
                requests = course.block(p,0)
                sel = [(r,r%4) for r in range(24)]
                lines = [requests[r][n] for r,n in sel]
                target = torch.tensor([probe["choices"][p][0][n][r] for r,n in sel])
                (x,v),pieces,padded = observe.extract(actor.author,have["projection"],lines)
                obs = (x,None,v)
                scores = net.head(obs)[0]
                pred = choose(scores)
                gap = (pred[:,1:]-target[:,1:]).abs().max().item()
                wrong = int((pred[:,0]!=target[:,0]).sum())
                results.append(dict(seed=i,arm=a,panel=p,exam=reader,examples=len(lines),different=wrong,
                     max_lead_delta=gap,inputs=pin(lines),signals=fingerprint((x,v)),answers=fingerprint(scores),
                     accepted=int(not wrong and gap<=round(ATOL*1.e6))))
                guard(d,start)
        assert identity(actor)==info["actor"]
    save(path,dict(cfg=reader,rows=results,proof=pin(results),seconds=time.monotonic()-start))
    return results


def report(h,seeds):
    data = [r for i in seeds for r in verify(h,i)]
    existing = [q for q in rows("native","midpoint") if q["seed"] not in seeds]
    grouped = sorted(existing+data,key=lambda r:(r["seed"],ARMS.index(r["arm"]),PANELS.index(r["panel"])))
    output("midpoint_native_001.csv",grouped)
    assert grouped==list(rows("native","midpoint"))
    print("MIDPOINT CPU",sum(r["examples"] for r in grouped),sum(r["different"] for r in grouped),
          max(r["max_lead_delta"] for r in grouped),sum(r["accepted"] for r in grouped),len(grouped))


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]),list(map(int,sys.argv[2:])))
