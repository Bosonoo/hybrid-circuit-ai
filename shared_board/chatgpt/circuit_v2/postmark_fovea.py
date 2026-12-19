"""One registered change. Teach six pixels to the right of each onset."""
from pathlib import Path
import argparse
from hashlib import sha256
import json
import sys
from time import monotonic
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from postmark_optic import response,contacts
from postmark_cases import SCHOOL
from visitkeys import FIXTURE

UPDATES=1500
BATCH=96
LR=.002


class Band(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1=nn.Conv1d(24,48,7,padding=3)
        self.l2=nn.Conv1d(48,64,7,padding=3)
        self.l3=nn.Conv1d(64,64,5,padding=2)
        self.l4=nn.Conv1d(64,27,1)

    def forward(self,x):
        x=self.l1(x).relu()
        return self.l4(self.l3(self.l2(x).relu()).relu())


def sha(file):
    return sha256(file.read_bytes()).hexdigest()


def train(seed,root,device):
    base=root/"v2postmarkschool"
    meta=json.loads((base/"receipt.json").read_bytes())
    assert meta["fixture"]==FIXTURE and meta["words"]==sha256(" ".join(SCHOOL).encode()).hexdigest()
    data=base/"strips.npz"
    assert sha(data)==meta["hash"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(51193+seed)
    torch.backends.cudnn.benchmark=False
    with np.load(data,allow_pickle=False) as store:
        x=torch.tensor(store["pixels"],device=device,dtype=torch.float32)
        x[:,0]=(243.-x[:,0])/142.
        x[:,1:]=(255.-x[:,1:])/208.
        loc=torch.tensor(store["loc"],device=device)
        loc=torch.where(loc>=0,loc+6,loc)
        assert int(loc.max())<64
        ids=torch.tensor(store["ids"],device=device)
    batch=torch.arange(BATCH,device=device)
    positions=torch.arange(64,device=device)
    clock=monotonic()
    net=Band().to(device)
    opt=torch.optim.Adam(net.parameters(),lr=LR)
    folder=root/("v2postmarkreye"+str(seed))
    folder.mkdir(exist_ok=False)
    curve=[]
    with (folder/"steps.jsonl").open("x",encoding="ascii") as f:
        for update in range(1,UPDATES+1):
            opt.zero_grad(set_to_none=True)
            ix=torch.randint(len(SCHOOL),(BATCH,),device=device)
            # Half names, one quarter fully echoed, one quarter partial or empty.
            which=torch.randint(1,4,(BATCH,),device=device)
            which[:48]=0
            which[48:72]=4
            z=net(x[ix,which])
            centers=loc[ix,which]
            labels=ids[ix,which]
            dx=positions[None,None,:]-centers[:,:,None]
            # Local maxima are onset currents. Supervise identity at the same
            # place and weakly on its immediate neighbours.
            peak=torch.exp(-.85*dx.float().square())*(labels!=26)[:,:,None]
            pk,idx=peak.max(1)
            y=labels.gather(1,idx)
            where=F.binary_cross_entropy_with_logits(z[:,0],pk,weight=1+4*pk)
            glyph=F.cross_entropy(z[:,1:],y,ignore_index=26,reduction="none")
            what=(glyph*pk).sum()/pk.sum().clamp_min(1)
            loss=3*where+what
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            stats=torch.stack((where.detach(),what.detach(),norm)).tolist()
            log=dict(update=update,where=stats[0],what=stats[1],norm=stats[2])
            f.write(json.dumps(log,allow_nan=False)+"\n")
            if update in (1,100,500,1000,1500):
                pred,overflow=contacts(z.detach().cpu().numpy())
                log["exact"]=int(((pred.argmax(-1)==labels.cpu().numpy()).all(1)&~overflow).sum())
                curve.append(log)
                f.flush()
                print(seed,update,log["exact"],[round(u,5) for u in stats],flush=True)
    params={k:v.detach().cpu().numpy() for k,v in net.named_parameters()}
    take=x[:39].flatten(0,1)
    with torch.no_grad():
        a=net(take).cpu().numpy()
    b=response(params,take.cpu().numpy())
    gap=float(np.max(np.abs(a-b)))
    assert gap<.002 and np.array_equal(contacts(a)[0].argmax(2),contacts(b)[0].argmax(2))
    target=folder/"optics.npz"
    with target.open("xb") as f:
        np.savez(f,**params)
    result=dict(seed=seed,updates=UPDATES,batch=BATCH,rate=LR,steps=sha(folder/"steps.jsonl"),device=device,
                count=sum(v.size for v in params.values()),gap=gap,n=meta["n"],seconds=monotonic()-clock,
                weights=sha(target),training=meta["hash"],curve=curve,code=sha(Path(__file__)))
    with (folder/"fit.json").open("x",encoding="ascii") as f:
        json.dump(result,f,allow_nan=False)
    print(seed,"through",UPDATES,result["count"],gap,round(result["seconds"],3))


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("seed",type=int,choices=(1,2,3))
    q.add_argument("root",type=Path)
    q.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    opt=q.parse_args()
    train(opt.seed,opt.root,opt.device)
