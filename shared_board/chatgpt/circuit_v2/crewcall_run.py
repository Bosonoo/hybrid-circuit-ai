"""CREWCALL. One model sees two assignments and emits either a name or an event."""
from pathlib import Path
import time,sys,math,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crewcall_cases as c
import grover_run as g
from grover_run import nn,torch,F,b,read,sha,digest,save,restore


def site(home,i,arm):
    assert i in (1,2,3)and arm in c.ARM
    return home/f"v2crewcall{i}"/arm


def scripts():
    return {k:sha(Path(__file__).with_name(k+".py"))for k in
            ("crewcall_cases","crewcall_run","grover_cases","grover_run","book_cell","book_scan")}


class Actor(nn.Module):
    def __init__(self,gru):
        super().__init__()
        self.gru=gru
        self.embedding=nn.Embedding(len(c.WORDS),32)
        nn.init.normal_(self.embedding.weight,std=.025)
        if gru:
            self.layer=nn.GRU(32,64,batch_first=True)
            self.project=nn.Linear(64,32,bias=False)
        else:
            self.layers=nn.ModuleList(b.Contacts(32,2,False)for _ in range(2))

    def forward(self,x,state=None):
        # There is no boundary anywhere inside a trial, including symbol zero.
        v=self.embedding(x)*math.sqrt(32)
        if self.gru:
            v,after=self.layer(v,state)
            v=self.project(v)
        else:
            if state is None:state=tuple((v.new_zeros(len(x),32),v.new_zeros(len(x),32))for _ in self.layers)
            mask=torch.zeros_like(x,dtype=torch.bool).unsqueeze(-1)
            after=[]
            for layer,s in zip(self.layers,state,strict=True):
                v,s=layer(v,s,mask)
                after.append(s)
        return F.linear(b.norm(v),self.embedding.weight),after


def arrays(rows):
    inputs=torch.tensor([x for x,y in rows])
    gold=torch.tensor([(*y,*([-100]*(4-len(y)))) for x,y in rows])
    return inputs,gold


def make(i,arm):
    assert tuple(c.check())==c.EXPECTED
    sets=c.deck(arm=="shuffled")
    torch.manual_seed(871271+i)
    gru=arm in ("gru","plain")
    model=Actor(gru)
    decay=0. if arm in ("raw","plain")else .2
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=decay,foreach=False)
    (x,y),(m,_)=map(arrays,sets[:2])
    assert int((y>=0).sum())==864
    teacher=torch.cat((x,y[:,:3].clamp_min(0)),1)
    cfg=dict(seed=i,arm=arm,net=digest(model.state_dict()),parent="none",params=b.count(model),
             state=64 if gru else 128,alphabet=c.seal(c.WORDS),train=c.seal(sets[0]),
             deck=c.seal(c.EXPECTED),batch=288,labels=864,clip=1.,rate=.003,decay=decay,
             steps=c.N,script=scripts(),engine=str(torch.__version__))
    return cfg,model,opt,teacher,y,sets,(x,m)


def cut(z):
    best=z.topk(2,dim=-1).values
    return z.argmax(-1).masked_fill(best[...,0]-best[...,1]<=1.e-6,33)


@torch.no_grad()
def generate(model,x):
    z,state=model(x)
    out=[]
    retired=torch.zeros(len(x),dtype=torch.bool)
    for j in range(4):
        last=z[:,-1]
        pick=cut(last).masked_fill(retired,c.END)
        out.append(pick)
        retired=retired|pick.eq(c.END)|pick.eq(33)
        if j<3:
            inp=pick.masked_fill(retired,c.END)
            z,state=model(inp[:,None],state)
    vals=torch.stack(out,1)
    return (vals*torch.tensor([1,34,34**2,34**3])).sum(1).tolist()


@torch.no_grad()
def verify(model,teacher,y):
    a=teacher[:32,:6].clone()
    z,s=model(a)
    _,s0=model(a[:,:4])
    suffix,s1=model(a[:,4:],s0)
    gap=float((suffix-z[:,4:]).abs().max())
    assert gap<=1.e-5 and torch.equal(cut(suffix),cut(z[:,4:]))
    assert torch.equal(a[::2,:5],a[1::2,:5])
    assert torch.equal(z[::2,:5],z[1::2,:5])
    correct=generate(model,a)
    alternative=y[:32].roll(4,0).clamp_min(0)
    tx=torch.cat((a,alternative[:,:3]),1)
    assert not torch.equal(tx,teacher[:32])
    before,_=model(teacher[:32])
    after,_=model(tx)
    assert torch.equal(before[:,:6],after[:,:6])
    assert correct==generate(model,tx[:,:6])
    return dict(gap=gap,prefix=digest(z),choices=c.seal(correct),carry=digest(s))


def learn(model,opt,teacher,y,receipt):
    opt.zero_grad(set_to_none=True)
    v,_=model(teacher)
    z=v[:,5:]
    loss=F.cross_entropy(z.reshape(-1,33),y.flatten(),ignore_index=-100)
    loss.backward()
    clip=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
    norm=float(clip)
    grad=digest(tuple(p.grad for p in model.parameters()))if receipt else ""
    opt.step()
    n=int(((cut(z.detach())==y)|(y<0)).all(1).sum())
    note=None
    if receipt:
        note=dict(grad=grad,net=digest(model.state_dict()),optimizer=digest(opt.state_dict()),
                  exact=n,loss=float(loss.detach()),norm=norm)
    return n,norm,note


def assess(net,sets,xs,step,count,grad):
    row=dict(step=step,floor=count,peak=grad)
    for index in (0,1):
        prefix=c.SPLITS[index]
        path=generate(net,xs[index])
        stats=c.tally(sets[index],path)
        row[prefix]=stats["hit"]
        for k in ("who","scene","both","groups"):
            row[prefix+"_"+k]=stats[k]
        row[prefix+"_path"]=c.seal(path)
    return row


def snapshot(d,config,net,opt,j,curve,tape,seconds):
    assert shutil.disk_usage(d).free>17*2**30
    obj=dict(params=net.state_dict(),opt=opt.state_dict(),random=torch.get_rng_state(),
             curve=curve,tape=tape,seconds=seconds)
    p=d/f"step{j}.pt"
    if p.exists():
        prior=torch.load(p,map_location="cpu",weights_only=True)
        assert all(digest(prior[k])==digest(obj[k])for k in obj if k!="seconds")
        seconds[:]=prior["seconds"]
        ticket=sha(p)
    else:
        ticket=save(p,obj)
    save(d/f"step{j}.json",dict(step=j,config=c.seal(config),net=digest(obj["params"]),
         opt=digest(obj["opt"]),file=ticket,curve=c.seal(curve)))


def run(home,i,a,mode):
    assert mode in ("pilot","fit","exam","repeat")
    assert not any((q/".git").exists()for q in (home,*home.parents))
    assert shutil.disk_usage(home).free>17*2**30
    t0=time.monotonic()
    d=site(home,i,a)
    d.mkdir(exist_ok=True,parents=True)
    cfg,net,opt,x,y,sets,q=make(i,a)
    path=d/(mode+".json")
    if path.exists():
        assert read(path)["config"]==cfg
        print("verified prior",i,a,mode)
        return
    if mode=="pilot":
        checks=verify(net,x,y)
        first=assess(net,sets,q,0,-1,0.)
        t=time.monotonic()
        floor,peak=288,0.
        for j in range(1,111):
            n,v,_=learn(net,opt,x,y,j>100)
            floor,peak=min(floor,n),max(peak,v)
            if j==100:mid=assess(net,sets,q,100,floor,peak)
        dt=time.monotonic()-t
        projected=dt*c.N/110*1.25+120.
        outcome=int(projected<=7200)
        save(path,dict(config=cfg,seconds=dt,projected=projected,allow=outcome,
              initial=first,mid=mid,sample=checks,model=digest(net.state_dict())))
        print("CREWCALL",i,a,mode,dt,projected,outcome,checks["gap"],flush=True)
        return
    starter=site(home,1,"gru"if a in ("plain","gru")else "rc")/"pilot.json"
    prelim=read(starter)
    assert prelim["config"]["script"]==cfg["script"]and prelim["allow"]
    if mode=="fit":
        at=0
        tape=[]
        seconds=[]
        curve=[assess(net,sets,q,0,-1,0.)]
        for j in reversed(c.SAVES):
            if not(d/f"step{j}.json").exists():continue
            data=restore(d,cfg,net,opt,j)
            at=j
            curve,tape,seconds=data["curve"],data["tape"],data["seconds"]
            assert assess(net,sets,q,j,curve[-1]["floor"],curve[-1]["peak"])==curve[-1]
            break
        offset=time.monotonic()
        floor,peak=288,0.
        for j in range(at+1,c.N+1):
            n,v,z=learn(net,opt,x,y,100<j<=110)
            if z is not None:tape.append(z)
            floor,peak=min(floor,n),max(peak,v)
            if j%c.FREQ:continue
            curve.append(assess(net,sets,q,j,floor,peak))
            seconds.append(time.monotonic()-offset)
            floor,peak=288,0.
            if j in c.SAVES:
                snapshot(d,cfg,net,opt,j,curve,tape,seconds)
                print("CREWCALL",i,a,j,curve[-1]["practice"],curve[-1]["monitor"],
                      round(sum(seconds),1),flush=True)
            offset=time.monotonic()
        assert len(tape)==10 and len(curve)==321
        if a in ("rc","gru")and i==1:
            assert prelim["initial"]==curve[0]and prelim["mid"]==curve[1]
            assert tape[-1]["net"]==prelim["model"]
        save(path,dict(config=cfg,pilot=sha(starter),offset=at,tape=tape,curve=curve,
                       seconds=seconds,elapsed=time.monotonic()-t0))
        return
    fit=read(d/"fit.json")
    assert fit["config"]==cfg and fit["pilot"]==sha(starter)
    data=restore(d,cfg,net,opt,100)
    assert fit["curve"][:2]==data["curve"]
    for receipt in fit["tape"]:
        _,_,candidate=learn(net,opt,x,y,True)
        assert receipt==candidate
    for j in c.SAVES:
        obj=restore(d,cfg,net,opt,j)
        row=obj["curve"][-1]
        assert fit["curve"][:1+j//c.FREQ]==obj["curve"]
        assert assess(net,sets,q,j,row["floor"],row["peak"])==row
    assert obj["tape"]==fit["tape"]
    checks=verify(net,x,y)
    splits={}
    scores={}
    for k in (range(4) if mode=="exam"else reversed(range(4))):
        part=sets[k]
        raw,_=arrays(part)
        label=c.SPLITS[k]
        splits[label]=generate(net,raw)
        scores[label]=c.tally(part,splits[label])
        if k<2:assert c.seal(splits[label])==row[label+"_path"]
    value=dict(original=sha(d/"fit.json"),replay=c.seal(fit["tape"]),checks=checks,
               cases=splits,counts=scores,decision=c.marks(fit["curve"],scores))
    if mode=="repeat":assert value==read(d/"exam.json")["proof"]
    save(path,dict(config=cfg,proof=value,elapsed=time.monotonic()-t0))
    print("CREWCALL",i,a,mode,value["decision"],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for arg in sys.argv[3:]:
        i,a=arg.split("/")
        run(Path(sys.argv[1]),int(i),a,sys.argv[2])
