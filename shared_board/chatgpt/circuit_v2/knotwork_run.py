"""KNOTWORK. Independent CPU fits, numerical restart and exact free spelling."""
from pathlib import Path
import sys
import time
import os
from shutil import disk_usage
from hashlib import sha256
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import knotwork_cases as c
import knotwork_cell as cell
from towline_run import stamp,save,read,digest

HOLD="d13e4fc4df03ebdaa72b2dfcc63f19c1ce11cd381363184d020d1140c824e934"
BATCH=24
STEPS=360
ROUTE=("active","one","exchange")
SOURCE=("knotwork_run","knotwork_cases","knotwork_cell","towliner_cases",
        "towline_cell","towline_run","towline_cases","towpath_run",
        "crossorder_lesson","incharacter_lesson","incharacter_cases")


def config(i,info):
    assert info["held"]==HOLD and info["words"]==131
    return dict(seed=i,trial=i+705927,batch=BATCH,steps=STEPS,lr=.02,clip=1.,gain=c.GAIN,
        fade=c.FADE,limit=c.MAX,arms=list(c.ARMS),torch=str(torch.__version__),
        files={n:digest(Path(__file__).with_name(n+".py"))for n in SOURCE},**info)


def inspect(net,L,x,r,y,vocab):
    # An exact causal check on ordinary practice cases. No fit here.
    ages={}
    bank={v:j for j,v in enumerate(vocab)}
    for i,(_,msg,_,_) in enumerate(c.before.course(1)):
        if i>5:break
        ages[msg]=c.before.c.clauses(msg)
    for msg,clauses in ages.items():
        batch,query=c.expose([msg],bank)
        s=net.initial(1)
        pending=torch.zeros(1,len(bank))
        age=pending.clone()
        for row in clauses:
            for word in row:
                s,pending,age=cell.feed_word(net,s,pending,age,bank.get(word,-1))
            s,pending,age=cell.separator(net,s,pending,age)
        assert torch.allclose(s,net.hear(torch.from_numpy(batch)),atol=1.e-6,rtol=0.)
        assert torch.equal(age,torch.from_numpy(query))
    raw=cell.read(net,net.hear(x[:BATCH]),r[:BATCH])
    assert raw.shape==(BATCH,len(vocab))
    if isinstance(net,cell.Memory)and not net.recent:
        assert torch.equal(net(x[:BATCH]),raw)
    sparse=L.loss(raw,y[:BATCH])
    full=L.loss(raw,y[:BATCH],True)
    def dx(f):return torch.autograd.grad(f,raw)[0]
    assert (full-sparse).abs()<1.e-5 and (dx(sparse)-dx(full)).abs().max()<1.e-5
    check=torch.eye(len(vocab))*30.
    out,tie,_,_=L.decode(check)
    assert torch.equal(out,L.words)and not tie.any()
    assert torch.equal(L.decode(check.flip(0))[0],out.flip(0))
    assert len(L.terms)<cell.FULL and 3 in L.terms
    return dict(largest=L.last,channels=len(L.terms),numerical=float((full-sparse).detach().abs()))


def fit(net,letters,x,r,y):
    opt=torch.optim.Adam(net.parameters(),lr=.02)
    history=[]
    start=time.monotonic()
    for k in range(STEPS):
        pos=BATCH*(k%(len(x)//BATCH))
        z=slice(pos,pos+BATCH)
        opt.zero_grad(set_to_none=True)
        raw=cell.read(net,net.hear(x[z]),r[z])
        loss=letters.loss(raw,y[z])
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        record=dict(update=k+1,risk=float(loss.detach()),grad=float(norm))
        if k in (0,9,29,89,179,269,359):
            guess,tie,_,_=letters.decode(raw.detach())
            record.update(whole=int((guess.eq(y[z]).all(1)&~tie).sum()),after=stamp(net))
        history.append(record)
    return history,time.monotonic()-start


def sequence(v):
    return sha256(v.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def forward(net,s,r,method):
    if method=="exchange":
        assert len(s)%12==0 and isinstance(net,cell.Memory)
        # Same words, same question, opposite working item. Transfer the
        # coactivity only. The receiving reader keeps its question current.
        donor=s.reshape(-1,2,2,3,*s.shape[1:]).flip(2).reshape_as(s)
        assert torch.equal(s[:,0],donor[:,0])
        s=torch.cat((s[:,:1],donor[:,1:]),1)
    return cell.read(net,s,r,method=="one")


@torch.no_grad()
def exam(net,L,x,r,arm,back=False):
    net.eval()
    extra=arm in ("uniform","recent")
    methods=ROUTE if extra else ROUTE[:1]
    result={}
    order=list(range(0,len(x),72))
    if back:order.reverse()
    for start in order:
        v=x[start:start+72]
        s=net.hear(v)
        before=sequence(s)
        for key in methods:
            raw=forward(net,s,r[start:start+72],key)
            assert torch.isfinite(raw).all()
            guess,tie,margin,conf=L.decode(raw)
            idx=c.PANELS[start//288]+str((start%288)//72)
            small=guess[:,:L.last+1].tolist()
            assert (guess[:,L.last+1:]==-1).all()
            result.setdefault(key,{})[idx]=dict(pred=small,tie=tie.int().tolist(),
                gap=margin.tolist(),confidence=conf.tolist(),reader=sequence(raw),
                state=before,peak=raw.argmax(1).tolist())
        assert before==sequence(s)
    return result


def archive(p,net):
    if not p.exists():
        with p.open("xb")as f:
            np.savez(f,**{k:v.detach().numpy()for k,v in net.state_dict().items()})
    before=stamp(net)
    assert stamp(restore(p,net))==before


def restore(p,net):
    with np.load(p,allow_pickle=False)as d:
        net.load_state_dict({k:torch.from_numpy(d[k])for k in d.files},strict=True)
    return net


def work(h,i,phase):
    assert i in (1,2,3) and phase in ("check","fit","replay")
    assert disk_usage(h).free>13*2**30
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    info,arrays,_,vocab=c.material(h,i)
    cfg=config(i,info)
    x,r,fx,fr,y,pieces,tx,tr=[torch.from_numpy(v)for v in arrays]
    L=cell.Letters(pieces)
    if phase=="check":
        for arm in c.ARMS:
            net=cell.make(i,arm,len(vocab))
            diagnostic=inspect(net,L,x,r,y,vocab)
            print(i,arm,cell.count(net),net.size,diagnostic,flush=True)
        return
    folder=h/("v2knotwork"+str(i))
    folder.mkdir(exist_ok=True)
    receipt=save(folder/"settings.json",cfg)
    files={}
    for arm in c.ARMS:
        net=cell.make(i,arm,len(vocab))
        f=folder/(arm+".npz")
        g=folder/(arm+".json")
        origin=stamp(net)
        if phase=="fit"and not g.exists():
            assert disk_usage(h).free>12*2**30
            flawed=arm in ("mispaired","uniformbad")
            xx,rr=(fx,fr)if flawed else (x,r)
            qa=inspect(net,L,x,r,y,vocab)
            updates,t=fit(net,L,xx,rr,y)
            ident=stamp(net)
            archive(f,net)
            assert stamp(net)==ident
            start=time.monotonic()
            outcome=exam(net,L,tx,tr,arm)
            seconds=time.monotonic()-start
            save(g,dict(settings=receipt,source=origin,learned=ident,model=digest(f),qa=qa,
                 train=t,seconds=seconds,updates=updates,exam=outcome,
                 capacity=net.size,weights=cell.count(net)))
        data=read(g)
        assert data["settings"]==receipt and data["source"]==origin and digest(f)==data["model"]
        if phase=="replay":
            restore(f,net)
            assert stamp(net)==data["learned"] and data["exam"]==exam(net,L,tx,tr,arm,True)
        files[arm]=digest(g)
        print(i,phase,arm,round(data["train"],2),round(data["seconds"],2),flush=True)
    out=save(folder/"result.json",files)
    if phase=="replay":save(folder/"restart.json",dict(settings=receipt,result=out))


if __name__=="__main__":
    assert not sys.flags.optimize and sys.flags.isolated
    data=Path(sys.argv[1]).resolve()
    assert data==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    for seed in sys.argv[3:]:
        work(data,int(seed),sys.argv[2])
