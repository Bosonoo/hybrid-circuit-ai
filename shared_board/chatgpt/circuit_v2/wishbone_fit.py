"""WISHBONE. The word-current and the event are trained together across complete histories."""
from pathlib import Path
from time import monotonic
import sys
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wishbone_data as d
import wishbone_cell as cell
from wishbone_data import w,r,c,room

RATE=.004
COUNT=cell.N
MODES=("sample","fit","replay")


def files():
    return {k:w.digest(Path(__file__).resolve().parent/(k+".py"))for k in
            ("wishbone_fit","wishbone_cell","penrest_cell","seafold_read","seafold_wire",*d.code())}


def hidden(net,tape,keys,serial=False):
    shape=keys.shape
    code=tape[keys.flatten().long()].long()
    used=int(code.ne(0).sum(1).max())
    return net.local.layer(code[:,:used],serial).reshape(*shape,-1)


def lesson(net,inputs,j):
    # Do not pass these op / say / semantic targets into the forward step.
    sl=slice(j*c.BATCH,(j+1)*c.BATCH)
    lesson=inputs["practice"][sl].long()
    old=inputs["echo"][sl].long()
    item=torch.cat((lesson[:,:,0],old[:,0:1]),1)
    currents=hidden(net,inputs["activity"],item)
    evidence=inputs["choice"][item]
    start=net.begin(c.BATCH)
    live=start
    turns=[]
    for k in range(4):
        view=net.receive(currents[:,k],evidence[:,k],live)
        turns.append(view)
        live=view.state
    def joined(field):
        return torch.stack([getattr(v,field)for v in turns],dim=1).flatten(0,1)
    ordinary=net.receive(currents[:,4],evidence[:,4],start)
    loss=F.cross_entropy
    if j==0:
        assert not joined("answer").detach().any() and not joined("rule").detach().any()
        assert not ordinary.answer.detach().any()
        assert all(torch.equal(v.prediction.flatten(1),v.state.bank*9)for v in turns)
    return torch.stack((loss(joined("rule"),lesson[:,:,1].flatten()),
                        loss(joined("answer"),lesson[:,:,2].flatten()),
                        loss(joined("prediction").reshape(-1,COUNT),lesson[:,:,3:].reshape(-1),ignore_index=-1),
                        loss(ordinary.answer,old[:,1])))


def train(i,arm,inputs,sample,wait=lambda:None):
    net=cell.make(i,arm)
    start=w.flat(net)
    optim=torch.optim.Adam(net.parameters(),lr=RATE,foreach=False,fused=False)
    steps=[]
    for j in range(4 if sample else c.UPDATES):
        if j%64==0:wait()
        optim.zero_grad(set_to_none=True)
        terms=lesson(net,inputs,j)
        assert torch.isfinite(terms).all()
        terms.sum().backward()
        grad=[float(q.grad.norm())for q in (net.local.wire.weight,net.read.weight,net.change.weight,net.incoming.weight)]
        if j==0:assert grad[1]>0 and grad[0]==grad[2]==grad[3]==0
        if j==1:assert min(grad)>0
        norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
        steps.append([*terms.detach().tolist(),norm,*grad])
        optim.step()
    assert w.flat(net)!=start
    return net.eval().requires_grad_(False),dict(start=start,final=w.flat(net),num=sum(q.numel()for q in net.parameters()),steps=steps)


def root(h,i):
    return h/("v2wishbone"+str(i))


def open_net(h,i,arm):
    folder=root(h,i)
    info=w.read(folder/(arm+".json"))
    assert info["seed"]==i and info["arm"]==arm and info["code"]==files()
    assert info["dataset"]==w.digest(folder/"deck.json")
    net=cell.make(i,arm).eval().requires_grad_(False)
    q=info["fit"]
    assert w.flat(net)==q["start"]
    w.load_flat(folder/(arm+".f32"),net,q["num"],q["final"])
    return net,info


def run(h,i,mode):
    assert i in (1,2,3) and mode in MODES
    d.setup(h)
    wait=lambda:room.wait_disk(h)
    wait()
    data,deck=d.verify(h,i)
    folder=root(h,i)
    top=dict(seed=i,dataset=w.digest(folder/"deck.json"),code=files(),
             version=str(torch.__version__),batch=c.BATCH,rate=RATE,clip=1,arms={})
    rev=mode=="replay"
    times={}
    for arm in (reversed(cell.ARMS)if rev else cell.ARMS):
        clock=monotonic()
        net,details=train(i,arm,data,mode=="sample",wait)
        times[arm]=monotonic()-clock
        print(mode,i,arm,len(details["steps"]),details["num"],round(times[arm],2),
              [round(x,5)for x in details["steps"][-1][:4]],flush=True)
        if mode=="sample":continue
        path=folder/(arm+".f32")
        wait()
        if not rev and not path.exists():w.dump_flat(path,net)
        assert w.digest(path)==details["final"]
        receipt=dict(seed=i,arm=arm,fit=details,code=files(),dataset=top["dataset"])
        top["arms"][arm]=r.keep(folder/(arm+".json"),receipt,rev)
        copy,_=open_net(h,i,arm)
        assert w.flat(copy)==w.flat(net)
    if mode=="sample":return
    if rev:assert w.read(folder/"fit.json")["proof"]==top
    path=folder/(mode+".json")
    if path.exists():assert w.read(path)["proof"]==top
    else:w.write(path,dict(proof=top,seconds=times))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
