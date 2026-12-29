"""MIDPOINT. Score the actual decision currents and interchange only measured changes."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midpoint_fit as fit
from midpoint_fit import torch,wire,ARMS,Limit,folder,read,pin,save,sha,fingerprint,MID,STEPS
from midpoint_cases import PANELS, panel_lines, KEYS


def configs():
    for step in (MID,STEPS):
        for a in ARMS: yield a,a,step
    for a in ARMS[1:]:
        yield a,"fixed",STEPS
        yield "fixed",a,STEPS


def label(head,body,step):
    assert (head,body,step) in tuple(configs())
    return (head if head==body else head+"_head_"+body+"_body")+("_early" if step==MID else "")


def code():
    return dict(fit=pin(fit.code()),examine=sha(Path(__file__)))


def choose(scores):
    # Record top class, first versus second log lead and ordinary versus wait log lead.
    assert scores.dim()==2 and scores.size(1)==4 and torch.isfinite(scores).all()
    x,y = scores.topk(2,dim=1).values.unbind(1)
    return torch.stack((scores.argmax(1),((x-y)*1.e6).round().long(),
                        ((scores[:,0]-scores[:,1])*1.e6).round().long()),1)


def restore(i,base,provider,states,key,device):
    head,body,step = key
    net = wire.Reader(i,base,provider,body).eval().requires_grad_(False)
    net.head.load_state_dict(states[head][step]["head"],strict=True)
    net.apply_changes(states[body][step]["adapter"],body)
    return net.to(device)


def matrix(rows):
    tables = {}
    pos = 0
    for name in PANELS:
        count = len(KEYS[name])
        y = rows[pos:pos+count*96].view(count,24,4,3)
        tables[name] = y.transpose(1,2).contiguous().tolist()
        pos += count*96
    assert pos==len(rows)
    return tables


def private(d,stage):
    assert stage in ("exam","repeat")
    loc = d/(stage+".json")
    assert loc.resolve()==loc
    return loc


def check(d,stage):
    s = read(private(d,stage))
    assert s["stamp"]==pin(s["proof"]) and s["proof"]["code"]==code()
    return s


@torch.no_grad()
def run(h,i,stage):
    assert stage in ("exam","repeat")
    backwards = stage=="repeat"
    d = folder(h,i)
    if private(d,stage).exists():
        z = check(d,stage)
        if backwards: assert z["proof"]==check(d,"exam")["proof"]
        print("MIDPOINT already verified",i,stage,z["stamp"])
        return
    info,provider,base,evidence,prep = fit.environment(h,i,"questions")
    watch = Limit(d)
    assert pin([s for p in PANELS for s in panel_lines(p)])==info["questions"]["text"]
    packets = {a:fit.load(h,i,info,a) for a in ARMS}
    states = {a:doc[0] for a,doc in packets.items()}
    trained = {a:pin(doc[2]) for a,doc in packets.items()}
    watch()
    trials = {}
    costs = {}
    rev = -1 if backwards else 1
    before = fingerprint(base.state_dict())
    parts = len(evidence.lookup)
    assert parts==384
    for key in list(configs())[::rev]:
        arm = label(*key)
        m = restore(i,base,provider,states,key,"cuda")
        w = fingerprint(m.state_dict())
        if key[2]==STEPS:
            assert fingerprint(m.layer.state_dict())==packets[key[1]][2]["adapted"]
        torch.cuda.synchronize()
        start = time.monotonic()
        # Only the order of evaluation changes. The within-batch layout is fixed.
        log = [None]*parts
        for j in range(parts)[::rev]:
            log[j] = m(evidence.batch(j))
        u = torch.cat(log).cpu()
        elapsed = time.monotonic()-start
        assert fingerprint(m.state_dict())==w
        costs[arm] = round(elapsed*1000)
        trials[arm] = dict(head=key[0],body=key[1],step=key[2],model=w,raw=fingerprint(u),
                           choices=matrix(choose(u)))
        del m
        watch()
        print("MIDPOINT",stage,i,arm,parts*32,round(elapsed,2),flush=True)
    assert fingerprint(base.state_dict())==before
    proof = dict(seed=i,source=pin(info),code=code(),trained=trained,trials=trials)
    if backwards: assert proof==check(d,"exam")["proof"]
    save(private(d,stage),dict(stamp=pin(proof),proof=proof,ms=costs,prep=prep,stats=watch.stats()))
    print("MIDPOINT",stage,i,pin(proof),flush=True)


if __name__=="__main__":
    assert sys.argv[4]=="all"
    fit.start()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
