"""KEEPWATCH. Fit three small release contacts and replay on immutable synthetic light."""
from pathlib import Path
import sys
import os
os.environ.setdefault("OMP_NUM_THREADS","1")
import json
import math
import time
import shutil
import numpy as np
import torch
from torch.nn import functional as F
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parent))
import keepwatch_cases as c
import keepwatch_cell as cell
import keyway_world as scene

LOCK="d42048dafd2111119152e7f9a7de7ac37ae7bb58bd1deaf1b3be7d9640f41299"
FONT="080bcd1113b65c31e08fb5e433d3cad4c7f5dbf2f68e5c495033be31f6ce7106"
BOOK=("keepwatch_cell","keepwatch_cases","keepwatch_run","keyway_world")
FRAME=cell.FRAMES
ALL=cell.MODES
START,END=96,106


def folder(h,i):
    return h/("v2keepwatch"+str(i))


def digest(p):
    with p.open("rb") as f:
        from hashlib import file_digest
        return file_digest(f,"sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def store(p,data):
    if not p.exists():
        tmp=p.with_suffix(".new")
        with tmp.open("xb") as f:
            f.write(json.dumps(data,sort_keys=True,allow_nan=False).encode())
        tmp.rename(p)
    assert read(p)==data
    return digest(p)


def hashed(weights):
    f=sha256()
    for k,v in sorted(weights.items()):
        f.update(k.encode())
        f.update(v.detach().numpy().tobytes())
    return f.hexdigest()


def config(i):
    assert 1<=i<=3 and c.freeze()==LOCK
    return dict(seed=i,split=LOCK,atlas=FONT,states=dict(rc=8,gru=6,instant=16),
       dimension=cell.W,reference=cell.ROWS*cell.COLS,counts=cell.COUNTS,threshold=.5,
       learning=c.STEPS,batch=c.BATCH,ticks=c.T,learning_rate=c.LR,clip=1.,loss="binary",
       optimizer="Adam",start=START,end=END,torch=str(torch.__version__),
       files={n:digest(Path(__file__).with_name(n+".py")) for n in BOOK})


def init(i):
    models={}
    for kind in FRAME:
        torch.manual_seed(c.SEED+i)
        models[kind]=cell.Contact(kind)
    return models


def stream(pair,swap=None):
    n,t,r,w=pair.shape
    reference=pair[:,:1] if swap is None else swap[:,None]
    return cell.currents(np.broadcast_to(reference,pair.shape).reshape(n*t,r,w),
                     pair.reshape(n*t,r,w)).reshape(n,t,cell.W)


def measure(p):
    if shutil.disk_usage(p).free<6*(2**30):
        raise RuntimeError("free space below reserve")


def proof(models,opts):
    out={}
    for k,m in models.items():
        data=opts[k].state_dict()["state"]
        weights={str(n)+"_"+key:x for n,u in data.items()for key,x in u.items()}
        out[k]=dict(model=hashed(m.state_dict()),optimizer=hashed(weights))
    return out


def teach(p,seal,tiles,i,phase):
    pre=phase=="pre"
    models=init(i)
    opts={k:torch.optim.Adam(m.parameters(),lr=c.LR) for k,m in models.items()}
    if not pre:
        check=read(p/"pre.json")
        assert check["contact"]==digest(p/"pre.pt") and check["seal"]==seal
        data=torch.load(p/"pre.pt",map_location="cpu",weights_only=True)
        assert data["step"]==START and data["seal"]==seal
        for k,m in models.items():
            m.load_state_dict(data["weights"][k])
            opts[k].load_state_dict(data["optimizer"][k])
        assert proof(models,opts)==check["saved"]
        torch.random.set_rng_state(data["random"])
    losses=[]
    receipt=[]
    started=time.monotonic()
    for step in range(1 if pre else START+1,(END if pre else c.STEPS)+1):
        if step%24==1:
            measure(p)
        pair,target,_,meta=c.batch(tiles,i,step-1)
        x=stream(pair)
        y=torch.from_numpy(target)
        assert x.shape==(c.BATCH,c.T,cell.W)
        keys=c.stamp(meta)
        for k,m in models.items():
            o=opts[k]
            o.zero_grad(set_to_none=True)
            voltage,state=m(x)
            loss=F.binary_cross_entropy_with_logits(voltage,y)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            o.step()
            risk=float(loss.detach())
            accuracy=int(((voltage.detach()>=0)==y.bool()).sum())
            assert math.isfinite(risk)
            losses.append(dict(step=step,arm=k,loss=risk,correct=accuracy,norm=float(norm),stream=keys))
            if START<step<=END:
                receipt.append(dict(step=step,arm=k,voltage=hashed(dict(out=voltage,h=state))))
        if step==(START if pre else c.STEPS):
            record=dict(seal=seal,step=step,random=torch.random.get_rng_state(),
                       weights={k:m.state_dict()for k,m in models.items()},
                       optimizer={k:v.state_dict() for k,v in opts.items()})
            out=p/(phase+".pt")
            with out.open("xb") as f:
                torch.save(record,f)
            contact=digest(out)
            saved=proof(models,opts)
        if step==END:
            evidence=dict(teacher=c.stamp(receipt),tail=proof(models,opts))
            if not pre:
                assert check["proof"]==evidence
                assert check["steps"][-len(receipt):]==losses[:len(receipt)]
        if step%120==0 or step in (1,START,END):
            print(i,phase,step,[round(q["loss"],5)for q in losses[-3:]],flush=True)
    store(p/(phase+".json"),dict(seal=seal,contact=contact,saved=saved,proof=evidence,
          steps=losses,seconds=time.monotonic()-started))


def restore(p,i):
    assert config(i)==read(p/"settings.json")
    seal=digest(p/"settings.json")
    report=read(p/"fit.json")
    assert report["seal"]==seal and report["contact"]==digest(p/"fit.pt")
    assert report["proof"]==read(p/"pre.json")["proof"]
    models=init(i)
    data=torch.load(p/"fit.pt",map_location="cpu",weights_only=True)
    assert data["seal"]==seal and data["step"]==c.STEPS
    for k,m in models.items():
        m.load_state_dict(data["weights"][k])
        m.eval().requires_grad_(False)
        assert hashed(m.state_dict())==report["saved"][k]["model"]
    return models


def bits(on):
    return int(sum(int(v)<<j for j,v in enumerate(on)))


def judge(a,b,new,when):
    full=(1<<c.T)-1
    valid=when<c.T
    want=(1<<when)-1
    prior=int((b&want)==want)
    stable=int(a==full)
    revoked=int(valid and not (b&(1<<when)))
    mask=int(valid and not (a&(1<<when)))
    swap=int(valid and not (new&(1<<when)))
    return dict(stable=stable,prior=prior,visible=int(valid),immediate=revoked,
                entire=int(valid and b==want),obey=int(a==full and b==want and valid),
                masked=mask,swapped=swap,restarted=int(valid and revoked and b>=(1<<when)))


def tally(items):
    stats=[]
    for mode in ALL:
        for fam in c.FAMILIES:
            group=[z for z in items if z["arm"]==mode and z["family"]==fam]
            if not group:
                continue
            assert len(group)==c.N and len({z["j"]for z in group})==c.N
            for z in group:
                proof=judge(z["same"],z["changed"],z["exchange"],z["observed"])
                assert all(z[k]==v for k,v in proof.items())
            counts={k:sum(t[k] for t in group) for k in proof}
            n=counts["visible"]
            primary=int(n>0 and counts["obey"]*100>=99*n and counts["stable"]*100>=99*c.N and
                          (fam not in ("stop","motion","face","delay") or counts["immediate"]==n))
            gap=int(5*(counts["immediate"]-counts["masked"])>=4*n and
                    5*(counts["immediate"]-counts["swapped"])>=4*n)
            stats.append(dict(arm=mode,family=fam,n=c.N,hidden=c.N-n,**counts,
                         primary=primary,evidence=gap,passed=int(primary and gap)))
    return stats


def test(p,tiles,i,fam,wires):
    out=[]
    receipts=[]
    for j in range(0,c.N,c.BATCH//2):
        pair,target,opposite,meta=c.batch(tiles,i,j//(c.BATCH//2),fam)
        x=stream(pair)
        replace=stream(pair,np.repeat(opposite,2,axis=0))
        # Give the opposite reference only at the intervention. Everything
        # earlier, including recurrent signals and observed light, is shared.
        permute=torch.where(torch.from_numpy(target).bool()[:,:,None],x,replace)
        for k in ALL:
            model=wires.get(k)
            prob,tail=cell.compare(x,k,model)
            left,head=cell.compare(x[:,:4],k,model)
            right,end=cell.compare(x[:,4:],k,model,head)
            assert torch.equal(prob,torch.cat((left,right),dim=1)) and torch.equal(tail,end)
            swaps,_=cell.compare(permute,k,model)
            assert torch.isfinite(prob).all() and torch.isfinite(tail).all()
            receipts.append(hashed(dict(input=x,output=prob,boundary=head,end=end,swap=swaps)))
            flags=(prob>=0).tolist()
            sham=(swaps>=0).tolist()
            for row,m in enumerate(meta):
                a,b=bits(flags[2*row]),bits(flags[2*row+1])
                new=bits(sham[2*row+1])
                assert flags[2*row][:m["observed"]]==flags[2*row+1][:m["observed"]]
                out.append(dict(arm=k,family=fam,**m,same=a,changed=b,exchange=new,
                      **judge(a,b,new,m["observed"])))
    return dict(family=fam,fit=digest(p/"fit.json"),voltage=c.stamp(receipts),rows=out)


def final(p,seal,panels):
    rows=[r for fam in c.FAMILIES for r in panels[fam]["rows"]]
    stats=tally(rows)
    qualified={k:int(all(s["passed"] for s in stats if s["arm"]==k)) for k in ALL}
    return dict(seal=seal,arms=qualified,summary=stats,
            files={k:digest(p/(k+".json")) for k in c.FAMILIES},signals=c.stamp(rows))


def run(h,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize
    assert phase in ("pre","fit","test","replay")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    measure(h)
    p=folder(h,i)
    p.mkdir(exist_ok=True)
    tiles,stamp=scene.atlas(h)
    assert stamp==FONT
    seal=store(p/"settings.json",config(i))
    if phase in ("pre","fit"):
        assert not (p/(phase+".json")).exists() and not (p/(phase+".pt")).exists()
        teach(p,seal,tiles,i,phase)
        return
    replay=phase=="replay"
    if replay:
        assert (p/"result.json").exists()
    models=restore(p,i)
    panels={}
    with torch.no_grad():
        for fam in c.FAMILIES[::-1] if replay else c.FAMILIES:
            measure(p)
            doc=test(p,tiles,i,fam,models)
            store(p/(fam+".json"),doc)
            panels[fam]=doc
            print(i,phase,fam,[z["obey"] for z in tally(doc["rows"])],flush=True)
    receipt=final(p,seal,panels)
    result=store(p/"result.json",receipt)
    if replay:
        store(p/"restart.json",dict(result=result,signals=receipt["signals"]))
    print(i,phase,receipt["arms"],flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
