"""SOUNDINGS. Decompose the original learned update on its actual trajectory."""
from pathlib import Path
import sys
from time import monotonic
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
import torch.nn.functional as F
import estuary_run as m
from signpost_cell import GAIN,SIZE


def home(h,i,k):return h/f"v2soundings{k}{i}"


def programs():
    return dict(m.method(),soundings_run=m.r.digest(Path(__file__)))


def load(p,study,label):
    file=p/(label+".npz")
    assert m.r.digest(file)==study["files"][label]["file"]
    with np.load(file,allow_pickle=False)as records:
        state=m.State(*(torch.from_numpy(records[s].copy())for s in m.State._fields))
        start=(records["x"].copy(),records["down"].copy(),state,records["valid"].copy())
    assert m.snapshot(start)==study["files"][label]["state"]
    return start


def micro(q):
    assert torch.isfinite(q).all()
    return (q*1.e6).round().to(torch.long).tolist()


class Trace(m.e.Levels):
    """Observer hooks only. The parent consumes exactly its original evidence."""
    def update(self,memory,key,mark):
        y=super().update(memory,key,mark)
        assert self.observed is None
        n=self.gates
        x=torch.cat((key,mark),-1)
        r,z,v=F.linear(x,n.weight_ih,n.bias_ih).chunk(3,-1)
        a,b,c=F.linear(memory,n.weight_hh,n.bias_hh).chunk(3,-1)
        value=(v+c*(r+a).sigmoid()).tanh()
        hold=(z+b).sigmoid()
        write=1.-hold
        if self.kind=="gru":
            d=write
            j=write*value
        else:
            d=write*key.abs()
            j=(write*key)*value
        err=((1.-d)*memory+j-y).abs().max().item()
        assert err<1.e-6 and d.min()>=0 and d.max()<=1.00001
        active=(mark.amax(1)>0)[:,None]
        self.observed=(active,d.double(),j.double(),err)
        return y


def branch(net,hand,path,study,title,pairs):
    s=load(path,study,title+"_begin")
    art,_,y=pairs[0]
    truth=y^int(title=="revise")
    v=net.encode(torch.tensor(art,dtype=torch.float32)).double()
    cue=(GAIN/SIZE)*(v[:,0]-v[:,1])*torch.tensor(1.-2.*truth[:,None])
    n=net.levels
    def field(q):return q[2].memory.double()
    def project(z):return (z[:,0]*cue).sum(1)
    def component(z):return torch.einsum("tnw,nw->tn",z[:,:,0],cue)
    matrix=torch.eye(1,dtype=torch.float64)if n==1 else torch.tensor(m.e.A)
    initial=field(s)
    assert initial.shape==(256,n,32)and GAIN==14
    parts=initial.new_zeros((4,*initial.shape))
    parts[0,:,0]=initial[:,0]
    parts[1,:,1:]=initial[:,1:]
    worst=dict(state=0.,gap=0.,earlier=0.,write=0.)
    ledger=[]
    def observe(pos,active,d,j,clip):
        z=field(s)
        score=project(z)
        terms=component(parts)
        worst["state"]=max(worst["state"],float((z-parts.sum(0)).abs().max()))
        worst["gap"]=max(worst["gap"],float((score-terms.sum(0)).abs().max()))
        if pos in (0,4,8,16):
            ref=study["probes"][title+"_"+str(pos)]
            assert np.array_equal(ref["previous"],s[-1])and np.array_equal(ref["truth"],truth)
            old=torch.tensor(ref["margin"],dtype=score.dtype)
            worst["earlier"]=max(worst["earlier"],float((score-old).abs().max()))
        assert max(worst.values())<1.e-5,worst
        ledger.append(dict(k=pos,proof=m.snapshot(s),terms=micro(terms),margin=micro(score),
            positive=(score>0).int().tolist(),eligible=s[-1].astype(int).tolist(),
            marked=active[:,0].int().tolist(),fraction=micro(d.mean(-1)),
            incoming=micro((j*cue).sum(-1)),clip=clip.int().sum(-1).tolist()))
    blank=initial[:,0]*0
    observe(0,blank,blank,blank,blank)
    net.components=net.clipped=0
    prev=None
    for k,pair in enumerate(pairs[5:21],1):
        before=field(s)
        net.observed=None
        s,journal=m.learn(net,hand,s,pair)
        expected=study["events"][title+"_"+str(k)]
        if not prev:
            assert set(journal)==set(expected)
            prev={q:expected[q]-journal[q]for q in ("operations","clipping")}
            assert min(prev.values())>=0
        assert all(journal[q]+prev[q]==expected[q] if q in prev else journal[q]==expected[q]
                   for q in journal),k
        active,d,j,err=net.observed
        worst["write"]=max(worst["write"],err)
        d=d*active
        j=j*active
        q=matrix@parts
        q[:,:,0]-=d*parts[:,:,0]
        q[2,:,0]+=j
        q=torch.where(active[:,None],q,parts)
        exact=matrix@before
        exact[:,0]+=j-d*before[:,0]
        exact=torch.where(active[:,None],exact,before)
        # Account for every saturation and difference due to finite precision.
        residual=field(s)-exact
        q[3]+=residual
        parts=q
        clip=exact[:,0].abs()>1.+1.e-6
        observe(k,active,d,j,clip)
    return dict(trace=ledger,check=worst,offset=prev,clip=net.clipped,sites=net.components)


@torch.inference_mode()
def run(h,i,kind,phase):
    now=monotonic()
    assert i in (1,2,3)and kind in ("signed","gru")and phase in ("exam","replay")
    actor,hand,params=m.r.restore(h,kind,i)
    _,pairs,_,_,_,seal=m.cards()
    head=home(h,i,kind)
    head.mkdir(exist_ok=True)
    proof=dict(seed=i,model=kind,params=m.r.raw_weights(actor),hand=m.r.raw_weights(hand),
               scripts=programs(),deck=seal,inputs={},results={})
    assert proof["hand"]==params["hand"]
    order=lambda x:x[::-1]if phase=="replay"else x
    for rule in order(("base","chain")):
        site=m.site(h,i,kind)/rule
        a,b=(site/(v+".json")for v in ("exam","replay"))
        prior=m.r.read(a)["proof"]
        assert prior==m.r.read(b)["proof"]and prior["method"]==rule
        assert prior["config"]["owner"]==proof["params"]and prior["config"]["method"]==m.method()
        assert prior["study"]["deck"]==seal
        proof["inputs"][rule]=[m.r.digest(a),m.r.digest(b)]
        trials={}
        for title in order(("retain","revise")):
            model=Trace(actor,rule)
            trials[title]=branch(model,hand,site,prior["study"],title,pairs)
            assert m.r.raw_weights(model)==proof["params"]and m.r.raw_weights(hand)==proof["hand"]
            print("SOUNDINGS",i,kind,phase,rule,title,round(monotonic()-now,2),
                  max(trials[title]["check"].values()),flush=True)
        proof["results"][rule]=trials
    if phase=="replay":assert proof==m.r.read(head/"exam.json")["proof"]
    dest=head/(phase+".json")
    if dest.exists():assert proof==m.r.read(dest)["proof"]
    else:m.r.store(dest,dict(proof=proof,seconds=monotonic()-now))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3],sys.argv[4])
