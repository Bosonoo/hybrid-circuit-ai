"""BLUELEAF. Verify the real 52M stream transition on synthetic private-free histories."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worldschool_train as t
from worldschool_train import torch, fast, w, guard
import blueleaf_schedule as data
from seafold_read import pack, freeze


@torch.no_grad()
def calibration(net):
    wlen=256
    x=torch.arange(12*512,device="cuda").reshape(12,512)*31%4088+8
    x[:,:2]=torch.tensor([0,1],device="cuda")
    x[:,63:65]=torch.tensor([3,2],device="cuda")
    x[:,175:177]=torch.tensor([3,1],device="cuda")
    x[:,275:277]=torch.tensor([3,2],device="cuda")
    x[:,-1]=3
    prior=net.initial(len(x))
    assert pack(prior).shape==(12,28197)
    before=w.flat(net)
    fast.enable()
    def learn(inp,history,unseen):
        # Job of the examiner alone. No loss or optimizer during this check.
        assert unseen.shape==inp.shape
        return net(inp,history)
    values={}
    for dtype in ("f32","bf16"):
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=dtype=="bf16"):
            a,h=net(x[:,:wlen],prior)
            b,state=net(x[:,wlen:],h)
            z,end=net(x,prior)
            y,probe=learn(x,h,torch.zeros_like(x))
            y2,probe2=learn(x,h,torch.ones_like(x))
            assert torch.equal(y,y2)and torch.equal(pack(probe),pack(probe2))
            reset=(y-z).abs().max().item()
            final=(pack(end)-pack(probe)).abs().max().item()
            assert reset==final==0., (dtype,reset,final)
            scramble=x.clone()
            scramble[:,256:]=scramble.roll(1,0)[:,256:]
            g,other=net(scramble,prior)
            assert torch.equal(g[:,:256],z[:,:256]) and not torch.equal(g[:,256:],z[:,256:])
            d=torch.cat((a,b),1).float()-z.float()
            e=pack(state)-pack(end)
            logits,tail=d.abs().max().item(),e.abs().max().item()
            # A different GEMM shape can change rounding. Exact restoration
            # at the same window size is tested separately in the optimizer.
            assert logits<=(.0005 if dtype=="f32"else .25), (dtype,logits)
            assert tail<=(.0005 if dtype=="f32"else .05), (dtype,tail)
            assert torch.isfinite(pack(other)).all()
            values[dtype]=dict(no_label_effect=True,no_future_effect=True,reset=reset,final=final,
                 boundary=logits,carry=tail,changed=int((d.abs().amax(-1)>0).sum()),
                 greedy_changes=int((z.argmax(-1)!=torch.cat((a,b),1).argmax(-1)).sum()),
                 digest=freeze(pack(end)))
    assert before==w.flat(net)
    return values


def run(home,seed):
    assert 1<=seed<=3
    guard(home)
    data.fixture()
    net,_,_=t.base(home,seed)
    dest=home/f"v2blueleaf{seed}"
    dest.mkdir(exist_ok=True)
    result=calibration(net.eval())
    record=dict(writer=w.flat(net),reference=w.PARENTS[seed-1],seed=seed,validation=result,
                program=w.digest(Path(__file__)),core=w.stamp(w.code()),prior=t.QUICK)
    p=dest/"calibration.json"
    if not p.exists():t.note(p,record)
    assert w.read(p)==record
    print("BLUELEAF stream tests",seed,result,guard(home),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for seed in sys.argv[2:]:
        run(Path(sys.argv[1]),int(seed))
