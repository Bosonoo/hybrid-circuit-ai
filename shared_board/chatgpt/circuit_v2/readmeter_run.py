"""READMETER. Audit where a saved guided final-answer score changed."""
from pathlib import Path
import math
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import blueleaf_train as p
from blueleaf_train import w,fast,np,torch

T=p.SPAN


def align(dev):
    """Separate examiner positions. None of these labels reach net or its state."""
    x,y=dev.batch(0,dev.windows)
    layout=np.full((dev.n,dev.windows*T),-1,dtype="i4")
    for col,rows in enumerate(dev.plans):
        start=0
        for _,__,n,b,r,fold in rows:
            assert fold==1 and r>=1
            m=n-b-2
            assert m>=0
            begin=start+b
            assert x[begin//T,col,begin%T]==2
            step=np.arange(m+1,dtype="i4")
            stage=np.where(step==m,3,np.where(step==0,0,np.where(step<8,1,2)))
            period=(begin+step)//T>begin//T
            length=0 if m<=32 else 1 if m<=256 else 2
            layout[col,begin:begin+m+1]=stage+4*period+8*(r>1)+16*length
            start+=n
    marks=layout.reshape(dev.n,dev.windows,T).transpose(1,0,2).copy()
    assert np.array_equal(marks>=0,y!=-100)
    assert np.array_equal((marks>=0)&(marks%4==3),y==3)
    assert (y==3).sum()==192
    assert np.all(x[(marks>=0)&(marks%4==0)]==2)
    return marks,y


class Monitor:
    def __init__(self,net,dev):
        self.net=net
        self.marks,self.y=align(dev)
        self.i=0
        self.stats=np.zeros((48,7),dtype=np.float64)
        self.steps=[]

    def __getattr__(self,name):
        return getattr(self.net,name)

    def __call__(self,x,carry):
        z,nxt=self.net(x,carry)
        mask=self.marks[self.i]
        truth=self.y[self.i]
        self.i+=1
        if not np.any(mask>=0):
            return z,nxt
        group=mask[mask>=0]
        use=p.tensors(mask).ge(0)
        labels=p.tensors(truth)[use]
        scores=z[use].float()
        guess=scores.argmax(-1)
        loss=p.F.cross_entropy(scores,labels,reduction="none")
        stop=scores.log_softmax(dim=-1)[:,3].double().exp()
        same=(labels==guess)
        top=guess==3
        confidence=scores.max(-1).values.double()-scores.logsumexp(-1).double()
        obs=torch.stack([torch.ones_like(stop),same,top,loss,stop,
                        (-loss.double()).exp(),confidence.exp()],dim=-1).cpu().numpy()
        assert np.isfinite(obs).all()
        counts=np.zeros_like(self.stats)
        np.add.at(counts,group,obs)
        self.stats+=counts
        self.steps.append(w.stamp(counts.tolist()))
        return z,nxt

    def audit(self,score):
        assert self.i==len(self.marks)
        n,a,ends,loss,*_=self.stats.sum(0)
        assert n==score["labels"] and a==score["correct"]
        assert abs(loss/n-score["nll"])<=1e-6
        assert self.stats[3::4,0].sum()==192
        assert self.stats[3::4,1].sum()==self.stats[3::4,2].sum()
        return dict(counts=self.stats.tolist(),audit=w.stamp(self.steps))


def score(private,home,seed,split,phase,steps):
    assert phase in ("exam","repeat") and steps==sorted(set(steps)) and min(steps)>=0
    place=p.here(home,seed,split)
    directory=home/f"v2readmeter{seed}"/split
    directory.mkdir(exist_ok=True,parents=True)
    doc=w.read(place/"start.json")
    meta=doc["meta"]
    runs={0:(0,place/"start.json",doc["dev"]["scores"],doc["writer"])}
    p.timeline(place,meta)
    for path in place.glob("record[0-9]*.json"):
        row=w.read(path)
        if not row["eval"]:continue
        j=row["step"]
        if j not in runs or row["window"]>runs[j][0]:
            runs[j]=(row["window"],path,row["eval"]["scores"],row["writer"])
    assert all(j in runs for j in steps)
    p.guard(home)
    net,part,fixed=p.base(home,seed)
    fast.enable()
    _,dev,__,backing=p.material(private,home,seed,split)
    assert p.specification(home,seed,split,fixed,backing)==meta
    opt=torch.optim.Adam(part.parameters(),lr=p.STEP,foreach=False)
    # 'repeat' evaluates a fresh model in reverse order, including step zero.
    for j in (steps if phase=="exam"else reversed(steps)):
        out=directory/f"n{j}_{phase}.json"
        trial=directory/f"n{j}_exam.json"
        if out.exists():
            rec=w.read(out)["proof"]
            assert rec["teacher"]==w.digest(runs[j][1]) and rec["script"]==w.digest(Path(__file__))
            if phase=="repeat":assert rec==w.read(trial)["proof"]
            print("existing",seed,split,j,phase,flush=True)
            continue
        t0=time.monotonic()
        temp=p.guard(home)
        n,path,ref,writer=runs[j]
        if j:
            p.resume(place,n,meta,net,part,opt)
        else:
            if phase=="repeat" and len(steps)>1:
                del net,part,opt
                torch.cuda.empty_cache()
                net,part,old=p.base(home,seed)
                assert old==fixed
                opt=torch.optim.Adam(part.parameters(),lr=p.STEP,foreach=False)
            if split=="chat":
                q,v,_=p.previous(home,seed)
                p.resume(q,v,w.read(q/"start.json")["meta"],net,part,opt)
        assert w.flat(net)==writer and w.flat(net,part)==fixed
        observer=Monitor(net,dev)
        original,elapsed=p.evaluate(observer,dev,home)
        assert ref==original
        proof=dict(seed=seed,file=split,n=j,window=n,writer=writer,score=ref,
                   config=w.stamp(meta),teacher=w.digest(path),script=w.digest(Path(__file__)),
                   **observer.audit(original))
        del observer
        assert w.flat(net)==writer
        if phase=="repeat":assert proof==w.read(trial)["proof"]
        p.note(out,dict(proof=proof,elapsed=elapsed,seconds=time.monotonic()-t0,first=temp,last=p.guard(home)))
        print(seed,split,j,phase,ref["nll"],ref["labels"],round(elapsed,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    score(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5],
          list(map(int,sys.argv[6:])))
