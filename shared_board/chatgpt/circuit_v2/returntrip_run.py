"""RETURNTRIP. Interpret the previous decision using only the circuit's own voltages."""
from pathlib import Path
import sys,math,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import railpass_run as r
from railpass_run import g,c,torch,F
import test_returntrip_public as s

NAMES=("returntrip_run","test_returntrip_public","railpass_run","test_railpass_public",
        "grover_run","grover_cases","book_cell","book_scan")


def location(h,i,f,a):
    assert i in (1,2,3)and f in s.p.FAMILIES and a in s.ARMS
    return h/f"v2returntrip{i}"/f/a


def starting(h,i,f,a):
    baseline=r.loc(h,i,f,"separate")
    one=g.read(baseline/"exam.json")
    other=g.read(baseline/"repeat.json")
    assert one["proof"]==other["proof"] and one["config"]==other["config"]
    meta=one["config"]
    assert meta["base"]==g.sha(g.site(h,i,f)/"check.json")
    assert meta["seed"]==i and meta["learner"]==f and meta["arm"]=="separate"
    assert meta["stimuli"]==c.seal(s.p.course())
    code={k:g.sha(Path(__file__).with_name(k+".py"))for k in NAMES}
    assert all(code[k]==v for k,v in meta["code"].items())
    _,net,_,x,y=g.make(i,f)
    assert g.digest(net.state_dict())!=meta["initial"]
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.2,foreach=False)
    history=r.resume(baseline,meta,net,opt,s.p.STEPS)
    assert history==g.read(baseline/"fit.json")["rows"]
    assert g.digest(net.state_dict())==one["proof"]["weights"]
    net.eval().requires_grad_(False)
    assert all(t["hits"]==len(u)for t,u in zip(one["proof"]["ordinary"],x,strict=True))
    cfg=dict(seed=i,learner=f,arm=a,parent=g.sha(baseline/"repeat.json"),
             initial=g.digest(net.state_dict()),code=code,stimuli=meta["stimuli"],steps=s.p.STEPS,lr=.01)
    model=Retain(net,f,a)
    train=torch.optim.Adam([model.weight],lr=.01,foreach=False)
    return model,train,x,y,cfg,one["proof"]


class Retain(torch.nn.Module):
    def __init__(self,parent,f,a):
        super().__init__()
        self.body=parent
        self.weight=torch.nn.Parameter(torch.zeros(33),requires_grad=(a!="fixed"))
        self.gru=f=="gru"
        self.arm=a

    def gain(self,signal):
        current=g.b.norm(signal)
        ones=torch.ones_like(current[:,:1])
        x=torch.cat((current,ones),1)
        if self.arm=="fixed":return ones
        if self.arm=="constant":x=torch.ones_like(x)
        z=(x*self.weight).sum(-1,keepdim=True)/math.sqrt(33.)
        # The derivative at both endpoints must be taken from the interior.
        # The initial clamp primitive returned zero at exactly z=0 locally.
        bounded=torch.where(z<0.,torch.zeros_like(z),torch.where(z>4.,torch.full_like(z,4.),z))
        return torch.exp(-bounded)

    def step(self,signal,state):
        keep=self.gain(signal)
        x=signal[:,None,:]*math.sqrt(32.)
        body=self.body
        if self.gru:
            h=None if state is None else state*keep[None]
            y,tail=body.layer(x,h)
            last=g.b.norm(body.project(y[:,-1]))
        else:
            if state is None:state=body.initial(len(signal))
            blank=torch.zeros_like(x[:,:,:1],dtype=torch.bool)
            states=[]
            for layer,(v,d)in zip(body.layers,state,strict=True):
                x,st=layer(x,(v*keep,d*keep),blank)
                states.append(st)
            tail=tuple(states)
            last=g.b.norm(x[:,-1])
        return F.linear(last,body.embedding.weight[1:24]),tail,keep

    def forward(self,tokens,state=None):
        for line in tokens.unbind(1):
            z,state,_=self.step(self.body.embedding(line),state)
        return z,state

    def response(self,z,mode):
        base=self.body.embedding.weight[1:24]
        if mode=="hard":return base[z.argmax(-1)]
        prob=z.softmax(-1)
        if mode=="flat":prob=torch.full_like(prob,1/23)
        if mode=="scrambled":prob=prob.roll(7,1)
        return prob@base


def update(model,opt,x,y,j):
    opt.zero_grad(set_to_none=True)
    idx=s.p.course()[j-1]
    assert torch.equal(x[idx,0],y+1)
    first,h=model(x)
    last,_=model(x[idx],h)
    loss=.5*(F.cross_entropy(first,y)+F.cross_entropy(last,y[idx]))
    loss.backward()
    size=torch.nn.utils.clip_grad_norm_([model.weight],1.,error_if_nonfinite=True,foreach=False)
    assert all(v.grad is None for v in model.body.parameters())
    if j==1:assert size.item()>0
    opt.step()
    assert torch.isfinite(model.weight).all()
    row=dict(step=j,loss=loss.detach().item(),size=float(size),norm=float(model.weight.detach().norm()),
             first=int((r.selected(first)[1]==y).sum()),second=int((r.selected(last)[1]==y[idx]).sum()))
    if 100<j<=110:
        row["vector"]=g.digest(model.weight)
        row["moments"]=g.digest(opt.state_dict())
    return row


@torch.no_grad()
def parity(model,xs,prior,replay):
    for x,v in zip(xs,prior["ordinary"],strict=True):
        direct,_=model.body(x)
        logits,_=model(x)
        assert (direct-logits).abs().max()<1e-4
        choice=r.selected(logits)[1]
        assert c.code(choice.tolist())==v["hits_answers"]
    if replay:
        raw=r.exam(model,False)["self"]
        assert raw==prior["output"]["self"]
    return 1


@torch.no_grad()
def evaluate(model,x,y,reverse):
    model.eval()
    symbols=model.body.embedding(torch.arange(1,48))
    retained=model.gain(symbols).flatten().tolist()
    ordinary=[g.assess(model,u,v,"hits")for u,v in zip(x,y,strict=True)]
    start,cmds=s.deck()
    output={}
    result={}
    for mode in (reversed(s.TESTS)if reverse else s.TESTS):
        state=None
        here=model.body.embedding(torch.tensor(start)+1)
        q=model.body.embedding(torch.full((s.N,),47))
        rows=[]
        for j,services in enumerate(cmds,1):
            _,state,gain=model.step(here,state)
            _,state,_=model.step(model.body.embedding(torch.tensor(services)+24),state)
            logits,state,_=model.step(q,state)
            pred=r.selected(logits)[1]
            rows.append(dict(leg=j,answers=c.code(pred.tolist()),low=float(gain.min()),high=float(gain.max()),
                    mean=float(gain.double().mean()),total=float(gain.double().sum())))
            here=model.response(logits,mode)
        output[mode]=rows
        tally=s.score(rows,{},ordinary[2]["hits_answers"])
        result[mode]=[tally[u-1]["through"]for u,_ in s.LIMITS]
    return dict(ordinary=ordinary,gain=retained,weights=model.weight.detach().tolist(),output=output,
                result=result,route=c.seal(s.deck()),last=g.digest(model.state_dict()))


def run(h,i,f,a,mode):
    assert mode in ("fit","exam","repeat")
    assert shutil.disk_usage(h).free>17*2**30 and not any((v/".git").exists()for v in (h,*h.parents))
    begin=time.monotonic()
    d=location(h,i,f,a)
    d.mkdir(parents=True,exist_ok=True)
    model,opt,x,y,cfg,prior=starting(h,i,f,a)
    dest=d/f"{mode}.json"
    if dest.exists():
        assert g.read(dest)["config"]==cfg
        return
    parity(model,x,prior,a=="fixed")
    if mode=="fit":
        assert a!="fixed"
        rows=[]
        for j in (s.p.STEPS,100):
            if (d/f"step{j}.json").exists():
                rows=r.resume(d,cfg,model,opt,j)
                break
        initial=len(rows)
        for j in range(initial+1,s.p.STEPS+1):
            rows.append(update(model,opt,x[0],y[0],j))
            if j in (100,s.p.STEPS):r.save(d,cfg,model,opt,rows)
        assert g.digest(model.body.state_dict())==cfg["initial"]
        doc=dict(offset=initial,rows=rows)
    else:
        if a!="fixed":
            old=g.read(d/"fit.json")
            assert old["config"]==cfg
            rows=r.resume(d,cfg,model,opt,100)
            for j in range(101,111):rows.append(update(model,opt,x[0],y[0],j))
            assert rows==old["rows"][:110]
            assert r.resume(d,cfg,model,opt,s.p.STEPS)==old["rows"]
        v=evaluate(model,x,y,mode=="repeat")
        assert g.digest(model.body.state_dict())==cfg["initial"]
        if mode=="repeat":assert g.read(d/"exam.json")["proof"]==v
        doc=dict(proof=v)
    elapsed=time.monotonic()-begin
    g.save(dest,dict(**doc,seconds=elapsed,config=cfg))
    outcome=round(rows[-1]["loss"],7)if mode=="fit"else v["result"]
    print("RETURNTRIP",i,f,a,mode,round(elapsed,2),outcome,flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for item in sys.argv[3:]:
        i,f,a=item.split("/")
        run(Path(sys.argv[1]),int(i),f,a,sys.argv[2])
