"""FLYLOOP. Train then re-open both the mid-fit and final checkpoints elsewhere."""
from pathlib import Path
import sys,json,hashlib,time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyloop_cell as models
import flyloop_cases as c
from flyloop_exam import seal,evaluate,decision

N=384
FIRST=100


def site(root,i,arm):
    assert i in (1,2,3) and arm in models.ARMS
    return root/f"v2flyloop{i}"/arm


def scripts():
    return {k:seal(Path(__file__).with_name("flyloop_"+k+".py").read_bytes())
            for k in ("cases","cell","exam","run")}


def save(p,t):
    with p.open("x",encoding="utf8",newline="\n") as fp:
        json.dump(t,fp,sort_keys=True,separators=(",",":"),allow_nan=False)


def digest(m):
    return seal(*[q for q in m.state_dict().values()])


def init(i,arm):
    m=models.create(arm,i)
    opt=torch.optim.Adam(m.parameters(),lr=.015,foreach=False)
    return m,opt


def state(m,opt):
    return dict(net=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state())


def install(m,opt,t):
    m.load_state_dict(t["net"])
    opt.load_state_dict(t["optimizer"])
    torch.set_rng_state(t["rng"])


def label(v):
    radius=v.norm(dim=-1)
    # Auxiliary replay fingerprint only. Success uses continuous angle and amplitude.
    return torch.where(radius<=.15,-1,((torch.atan2(v[...,1],v[...,0])*(12/np.pi)).round().long()%24))


def cut_probe(m,i):
    x,_,_=c.decks(i,880603)
    a,rest=x[:13],x[13:]
    _,s=m.flow(a)
    return rest,s[-1].clone()


def finish(m,i,obs,s):
    x,_,_=c.decks(i,880603)
    assert torch.equal(x[13:],obs)
    a,state=m.flow(obs,s)
    all_out,all_state=m.flow(x)
    assert torch.equal(label(a),label(all_out[13:]))
    gap=max((a-all_out[13:]).abs().max().item(),(state-all_state[13:]).abs().max().item())
    assert gap<.0001
    return dict(carry=seal(s,obs),next=seal(a,state),discrete=seal(label(a)),gap=gap)


def step(m,opt,i,j):
    x,y,_=c.decks(i,j)
    opt.zero_grad(set_to_none=True)
    out,hidden=m.flow(x)
    # The point supervision is available at all practice ticks, silence included.
    loss=(out-y).square().mean()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(update=j,demo=seal(x,y),loss=float(loss.detach()),gradient=float(norm),
        out=seal(out,hidden),choice=seal(label(out)),net=digest(m))


def checks(seed):
    layout=c.verify()
    for arm in models.ARMS:
        m,opt=init(seed,arm)
        x,y,_=c.decks(seed,55)
        out,h=m.flow(x)
        # Perturb only the future and examiner copy.
        alt=x.clone()
        alt[12:,:,:2]*=-1
        y.zero_()
        u,v=m.flow(alt)
        assert torch.equal(out[:12],u[:12]) and torch.equal(h[:12],v[:12])
        out.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        if arm=="local":
            assert (m.flow(x,link="sham")[0]-out).abs().max()<1e-4
        length=len(x)
        well=c.decks(seed,55)
        info=well[2]
        info["clock"]=20*x[...,6].numpy()
        true=well[1].numpy()
        assert all(v["both"]==4 for v in decision(true,true,info))
        assert [v["both"] for v in decision(np.zeros_like(true),true,info)]==[0,0,0,4]
        a=info["bounds"][0]
        altered=true.copy()
        altered[a:]=true[a:,np.arange(len(true[0]))^1]
        assert all(v["both"]==4 for v in decision(altered,true,info,True))
        assert [v["both"] for v in decision(altered,true,info)]==[0,0,0,4]
    print("FLYLOOP check",seed,layout,flush=True)


def run(root,i,arm,phase):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if phase=="check":
        checks(i)
        return
    assert phase in ("fit","replay") and not sys.flags.optimize
    path=site(root,i,arm)
    path.mkdir(exist_ok=True,parents=True)
    result=path/(phase+".json")
    base=path/"fit.json"
    middle=path/"at100.pt"
    final=path/"final.pt"
    scores=path/"views.npz"
    version=scripts()
    start=time.monotonic()
    m,opt=init(i,arm)
    proof=dict(arm=arm,seed=i,start=digest(m),scripts=version,width=m.width,
               learned=sum(p.numel() for p in m.parameters()),version=str(torch.__version__))
    if result.exists():
        saved=json.loads(result.read_bytes())["proof"]
        assert saved["scripts"]==version and saved["start"]==proof["start"]
        for f in (middle,final,scores):
            assert saved[f.stem]==seal(f.read_bytes())
        print("FLYLOOP exists",i,arm,phase,flush=True)
        return
    if phase=="fit":
        trajectory=[]
        assert not any(p.exists() for p in [middle,final,scores])
        for j in range(1,N+1):
            point=step(m,opt,i,j)
            trajectory.append(point)
            if j==FIRST:
                with torch.no_grad():
                    obs,s=cut_probe(m,i)
                    probe=finish(m,i,obs,s)
                with middle.open("xb") as fd:
                    torch.save(dict(proof=proof,step=j,trace=trajectory,obs=obs,live=s,**state(m,opt)),fd)
            if j in (1,FIRST,200,N):
                print("FLYLOOP",i,arm,j,round(point["loss"],6),round(time.monotonic()-start,2),flush=True)
        with final.open("xb") as fd:
            torch.save(dict(proof=proof,step=N,**state(m,opt)),fd)
    else:
        prev=json.loads(base.read_bytes())
        old=prev["proof"]
        for f in (middle,final,scores):
            assert old[f.stem]==seal(f.read_bytes())
        snap=torch.load(middle,map_location="cpu",weights_only=True)
        assert snap["proof"]==proof and snap["step"]==FIRST
        trajectory=prev["training"]
        assert snap["trace"]==trajectory[:FIRST]
        install(m,opt,snap)
        assert digest(m)==trajectory[FIRST-1]["net"]
        with torch.no_grad():
            probe=finish(m,i,snap["obs"],snap["live"])
        assert probe==old["probe"]
        for j in range(FIRST+1,FIRST+11):
            assert step(m,opt,i,j)==trajectory[j-1], j
        last=torch.load(final,map_location="cpu",weights_only=True)
        assert last["proof"]==proof and last["step"]==N
        install(m,opt,last)
    trained=time.monotonic()-start
    assert digest(m)==trajectory[-1]["net"]
    stats,views=evaluate(m,phase=="replay")
    evaluated=time.monotonic()-start-trained
    if phase=="fit":
        with scores.open("xb") as dst:
            np.savez_compressed(dst,**views)
    else:
        with np.load(scores,allow_pickle=False) as data:
            assert set(data.files)==set(views)
            for k,t in views.items():
                assert np.array_equal(data[k],t)
    proof.update(probe=probe,last=digest(m),stats=stats,updates=N,
         course=seal(bytes.fromhex("".join(p["demo"] for p in trajectory))))
    for f in (middle,final,scores):
        proof[f.stem]=seal(f.read_bytes())
    if phase=="replay":
        assert proof==old
    log=dict(proof=proof,trained=trained,examined=evaluated)
    if phase=="fit":
        log["training"]=trajectory
    save(result,log)
    print("FLYLOOP saved",phase,arm,i,round(trained,2),round(evaluated,2),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3],sys.argv[4])
