"""FLYSWAP. Rebuildable local training and later interventions with no new fit."""
import sys,time,json
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyswap_cases as c
import flyswap_cell as cell
import flyloop_run as lib
from flyloop_exam import seal


def site(h,i,a):
    assert 1<=i<=3 and a in cell.ARMS
    return h/("v2flyswap"+str(i))/a


def codes():
    return {**lib.scripts(),**{k:seal(Path(__file__).with_name("flyswap_"+k+".py").read_bytes())
                                for k in ("cases","cell","run")}}


def fit(i,a):
    net=cell.make(a,i)
    return net,torch.optim.Adam(net.parameters(),lr=.01,foreach=False)


def step(net,opt,i,j):
    opt.zero_grad(set_to_none=True)
    x,y,e=c.training(i,j)
    out,h=net.flow(x)
    logits=out[e]
    loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),y.flatten())
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(step=j,loss=float(loss.detach()),norm=float(grad),data=seal(x,y),state=seal(out,h),
                right=int((logits.argmax(-1)==y).sum()),end=lib.digest(net))


def test(i):
    n=c.check()
    for arm in cell.ARMS:
        net,_=fit(i,arm)
        x,y,e=c.training(i,27)
        out,h=net.flow(x)
        after=x.clone()
        after[8:]=0.
        y[:]=0
        alt=net.flow(after)
        assert torch.equal(alt[0][:8],out[:8]) and torch.equal(alt[1][:8],h[:8])
        out[e].square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    print("FLYSWAP checked",i,n,flush=True)


@torch.no_grad()
def inspect(net,reverse):
    trials={}
    for panel in sorted(c.PANELS,reverse=reverse):
        start=time.monotonic()
        x,y,e=c.panel(panel)
        base,s=net.flow(x)
        donor=torch.arange(x.shape[1]).view(-1,6).roll(3,1).flatten()
        assert torch.equal(x[4:],x[4:,donor])
        moved=net.flow(x[4:],s[3][donor])[0]
        u={"normal":base,"swap":torch.cat((base[:4,donor],moved))}
        if net.arm=="local":
            for label in ("sham","cut"):
                u[label]=net.flow(x,route=label)[0]
        arms={}
        for label,logits in u.items():
            assert torch.isfinite(logits).all()
            target=y[:,donor] if label=="swap" else y
            decision=logits[e].argmax(-1)
            scores=logits[e[-1]]
            top=scores.topk(2,dim=1).values
            # Ambiguous scores are logged. Ties count against a unique final answer.
            guess=torch.where(top[:,0]-top[:,1]>1e-6,decision[-1],-1)
            power=logits.softmax(-1)
            assert torch.isfinite(power).all()
            arms[label]=dict(hash=seal(logits),gap=float((base-logits).abs().max()),
                decisions=guess.tolist(),through=(decision==target).sum(1).tolist(),
                loss=float(torch.nn.functional.cross_entropy(scores,target[-1])),
                tied=int((guess<0).sum()))
        trials[panel]=dict(tag=seal(x,y),ticks=len(x),state=seal(s),arms=arms)
    return trials


def run(h,i,a,phase):
    assert not sys.flags.optimize and phase in ("check","fit","replay")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if phase=="check":return test(i)
    rev=phase=="replay"
    p=site(h,i,a)
    p.mkdir(parents=True,exist_ok=True)
    early,final=p/"step100.pt",p/"final.pt"
    dest=p/(phase+".json")
    begin=time.monotonic()
    model,opt=fit(i,a)
    proof=dict(seed=i,arm=a,width=model.width,n=model.n,scripts=codes(),
          first=lib.digest(model),version=str(torch.__version__))
    if dest.exists():
        old=json.loads(dest.read_bytes())["proof"]
        assert old["scripts"]==codes() and old["last"]==seal(final.read_bytes())
        return
    if not rev:
        assert not early.exists() and not final.exists()
        trajectory=[]
        for j in range(1,513):
            point=step(model,opt,i,j)
            trajectory.append(point)
            if j==100:
                with torch.no_grad():
                    x,_,_=c.training(i,81479)
                    _,ss=model.flow(x[:9])
                    remain,carry=x[9:].clone(),ss[-1].clone()
                    resumed=seal(*model.flow(remain,carry))
                with early.open("xb") as out:
                    torch.save(dict(proof=proof,trace=trajectory,obs=remain,carry=carry,**lib.state(model,opt)),out)
            if j in (1,100,256,512):
                print("FLYSWAP",i,a,j,round(point["loss"],4),round(time.monotonic()-begin,2),flush=True)
        with final.open("xb") as out:torch.save(model.state_dict(),out)
    else:
        previous=json.loads((p/"fit.json").read_bytes())
        q=previous["proof"]
        assert q["middle"]==seal(early.read_bytes()) and q["last"]==seal(final.read_bytes())
        snapshot=torch.load(early,map_location="cpu",weights_only=True)
        trajectory=previous["trajectory"]
        assert proof==snapshot["proof"] and trajectory[:100]==snapshot["trace"]
        lib.install(model,opt,snapshot)
        with torch.no_grad():
            resumed=seal(*model.flow(snapshot["obs"],snapshot["carry"]))
        assert resumed==q["resumed"]
        for j in range(101,111):
            assert step(model,opt,i,j)==trajectory[j-1]
        model.load_state_dict(torch.load(final,map_location="cpu",weights_only=True))
    assert lib.digest(model)==trajectory[-1]["end"]
    trained=time.monotonic()-begin
    proof.update(last=seal(final.read_bytes()),middle=seal(early.read_bytes()),resumed=resumed,
           endpoint=lib.digest(model),course=seal(bytes.fromhex("".join(x["data"] for x in trajectory))))
    model.eval()
    proof["trials"]=inspect(model,rev)
    if rev:assert proof==previous["proof"]
    elapsed=time.monotonic()-begin
    lib.save(dest,dict(proof=proof,trajectory=[] if rev else trajectory,training=trained,seconds=elapsed))
    print("FLYSWAP",i,a,phase,round(elapsed,2),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
