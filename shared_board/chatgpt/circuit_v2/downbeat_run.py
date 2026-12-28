"""DOWNBEAT. Restore competition at ordinary generation site 0 only on the first contact."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sparekey_live as replay
from sparekey_live import (original,torch,fit,prompts,control,deck,pin,validate,DECK,LIMIT,read,sha,save,
                  fingerprint,rows,parity,challenge,parent,train,Writer)
from upbeat_cell import POWER

ALL=("symmetric","confidence")
RESULT="v2downbeat28"


def delta(p,r,arm):
    assert arm in (*ALL,"none")and p.shape==(len(r),5)and r.shape==(len(p),1)
    w=p.square()
    if arm=="none":return r*0.
    if arm=="symmetric":
        return POWER*r*(w[:,:1]-w[:,1:].amax(1,True)).clamp_min(0.)
    a,b=w.topk(2,dim=1).values.split(1,dim=1)
    return POWER*r*(a-b)


class Talk(Writer):
    def __init__(self,t,shape):
        super().__init__(t,"both")
        self.shape=shape

    def signals(self,*args):
        memory,contact,details,state,bias,command,borrow,measure=super().signals(*args)
        assert bias.shape==(len(memory),17)and not bias[:,0].any()
        extra=delta(command[0],measure[5],self.shape)
        assert torch.isfinite(extra).all()and extra.max()<=POWER and extra.min()>=0
        bias=torch.cat((extra,bias[:,1:]),1)
        return memory,contact,details,state,bias,command,borrow,measure


def code():
    return dict(previous=pin(replay.code()),live=sha(Path(__file__)))


def confirm(h,i,a):
    assert a in ALL
    return replay.confirm(h,i,"need")


def prepare(h,out,i,a,ref,reverse,watch):
    t,meta=parent.author(h,out,i,"need")
    assert meta["model"]==ref["model"]["original"]and meta["n"]==52730115
    vote,f=train.load(h,i,"guide","cuda")
    assert f["cfg"]["source"]["threader"]==fingerprint(t.net.threader.state_dict())
    t.net["threader"]=train.Receiver(t.net.threader,vote)
    assert ref["model"]["model"]==fingerprint(t.net.state_dict())
    parity(Talk(t,"none"),ref)
    before=ref["scope"][1]
    watch()
    t=Talk(t,a)
    n=sum(p.numel()for p in t.net.parameters())
    assert n==ref["model"]["n"]and not any(p.requires_grad for p in t.net.parameters())
    after=challenge(t,reverse,watch)
    return t,dict(n=n,model=fingerprint(t.net.state_dict()),control=pin(ref)),(before,after)


def place(h,i,a):
    assert h==h.resolve()and h.is_dir()and i in (1,2,3)and a in ALL
    p=h/RESULT/(a+str(i))
    assert p.resolve()==p and not any((q/".git").exists()for q in p.parents)
    return p


@torch.no_grad()
def run(home,out,i,a,phase):
    assert phase in ("exam","repeat")and validate()==DECK
    begin=time.monotonic()
    target=place(home,i,a)
    target.mkdir(exist_ok=True,parents=True)
    loc=target/(phase+".json")
    if loc.exists():
        d=read(loc)
        assert d["stamp"]==pin(d["proof"])and d["proof"]["code"]==code()
        if phase=="repeat":assert d["proof"]==read(target/"exam.json")["proof"]
        return
    temps=[]
    def watch():
        assert sum(p.stat().st_size for p in target.parent.rglob("*")if p.is_file())<2**31
        temps.append(fit.guard(home,begin))
    watch()
    ref=confirm(home,i,a)
    before=pin(ref)
    t,weights,extra=prepare(home,out,i,a,ref,phase=="repeat",watch)
    assert weights["control"]==before
    tick=t.clock.ticks
    reverse=phase=="repeat"
    earlier=prompts.record(t,reverse,watch)
    data=control.simulate(t,reverse,watch)
    assert fingerprint(t.net.state_dict())==weights["model"]
    proof=dict(seed=i,arm=a,model=weights,earlier=earlier,data=data,deck=DECK,limit=LIMIT,
               scope=list(extra),steps=t.clock.ticks-tick,code=code(),engine=str(torch.__version__))
    if reverse:assert proof==read(target/"exam.json")["proof"]
    watch()
    stamp=pin(proof)
    save(loc,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-begin,
                  peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("DOWNBEAT",i,a,phase,proof["steps"],stamp[:12],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:
        for a in (ALL[::-1]if sys.argv[3]=="repeat"else ALL):
            run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),a,sys.argv[3])
