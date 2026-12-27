"""ANCHORLINE. Keep one prespecified detail across an unbroken route."""
import sys,math,time,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import backticket_run as old
import test_anchorline_public as s
from backticket_run import g,torch,r,c
from torch import nn
from torch.nn import functional as F


def site(h,i,f,a):
    assert i in (1,2,3)and f in s.u.p.FAMILIES and a in s.ARMS
    return h/f"v2anchorline{i}"/f/a


class Learner(nn.Module):
    def __init__(self,body,arm):
        super().__init__()
        self.body=body
        self.arm=arm
        self.value=nn.Linear(32,32,bias=False)
        self.hold=nn.Linear(64,32)
        self.read=nn.Linear(32,1)
        self.returning=nn.Linear(32,32,bias=False)
        for m in (self.read,self.hold,self.returning):
            nn.init.zeros_(m.weight)
            if m.bias is not None:nn.init.zeros_(m.bias)
        self.query=nn.Parameter(body.body.embedding.weight[47].detach()+.005*torch.randn(32))

    def emb(self,idx):
        return self.body.body.embedding(idx)

    def step(self,x,previous):
        state,m=(None,torch.zeros_like(x))if previous is None else previous
        u=g.b.norm(x)
        pair=torch.cat((u,m if self.arm=="feedback"else torch.zeros_like(m)),1)
        if self.arm=="constant":pair=torch.ones_like(pair)
        keep=self.hold(pair).sigmoid()
        m=keep*m+(1-keep)*self.value(u).tanh()
        addition=self.read(u).sigmoid()*(4.*self.returning(m).tanh())
        z,tail,_=self.body.step(x,state)
        return z+F.linear(addition,self.body.body.embedding.weight[1:24]),(tail,m)

    def ask(self,state):
        return self.step(self.query.expand(len(state[1]),-1),state)

    def forward(self,items,previous=None):
        for u in items.unbind(1):
            z,previous=self.step(self.emb(u),previous)
        return z,previous


def create(h,i,f,a):
    body,p=old.load(h,i,f,"constant")
    torch.manual_seed(509119+i)
    learner=Learner(body,a)
    part=[v for v in learner.parameters()if v.requires_grad]
    opt=torch.optim.Adam(part,lr=.01,foreach=False)
    files=(*p["programs"].keys(),"backticket_run","test_anchorline_public","anchorline_run")
    cfg=dict(seed=i,learner=f,arm=a,source=p["source"],base=p["base"],initial=g.digest(learner.state_dict()),
             train=c.seal(s.practice()),paths=c.seal(s.histories()),total=s.STEPS,amount=sum(v.numel()for v in part),
             live=(64 if f=="gru"else 128)+32,lr=.01,rng=509119+i,
             code={k:g.sha(Path(__file__).with_name(k+".py"))for k in files})
    assert all(cfg["code"][k]==v for k,v in p["programs"].items())
    assert not any(v.requires_grad for v in body.parameters())
    return learner,opt,cfg


def class_batch():
    pairs=c.deck()[0]
    x=torch.tensor([(1+a,24+b,47)for a,b,y in pairs])
    y=torch.tensor([y for a,b,y in pairs])
    return x,y


@torch.no_grad()
def verify(model,x):
    for rows in (x,x[:1]):
        z,state=model(rows)
        scores,tail=model.body(rows)
        assert torch.equal(z,scores) and g.digest(state[0])==g.digest(tail)
        _,hold=model(rows[:,:1])
        step,carry=model(rows[:,1:],hold)
        assert torch.equal(step,z) and g.digest(carry)==g.digest(state)
    return 1


def update(net,opt,x,y,j):
    opt.zero_grad(set_to_none=True)
    seq=torch.tensor(s.practice()[j-1]).T
    state=None
    target=x[seq[0],0]-1
    costs=[]
    hits=0
    for idx in seq:
        z,state=net(x[idx],state)
        costs.append(F.cross_entropy(z,y[idx]))
        hits+=int((r.selected(z)[1]==y[idx]).sum())
    q,_=net.ask(state)
    risk=.5*(torch.stack(costs).mean()+F.cross_entropy(q,target))
    risk.backward()
    size=torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"],1.,error_if_nonfinite=True,foreach=False)
    influence=float(net.returning.weight.grad.norm())
    entry=float(net.value.weight.grad.norm())
    if j==1:assert influence>0 and entry==0
    if j==2:assert entry>0
    assert all(v.grad is None for v in net.body.parameters())
    opt.step()
    row=dict(step=j,loss=risk.item(),norm=float(size),drive=entry,output=influence,
             answers=int((r.selected(q)[1]==target).sum()),count=hits,length=len(seq))
    if 100<j<=110:
        row.update(model=g.digest(net.state_dict()),optimizer=g.digest(opt.state_dict()))
    return row


@torch.no_grad()
def travel(net,mode):
    first,commands=s.histories()
    here=net.emb(torch.tensor(first)+1)
    q=net.emb(torch.full((s.CASES,),47))
    inputs=[net.emb(torch.tensor(x)+24)for x in commands]
    zero=torch.zeros(s.CASES,dtype=torch.long)
    actual=[torch.tensor(row)for row in s.route()]
    rows=[]
    def leg(i,here,state,faults):
        _,state=net.step(here,state)
        _,state=net.step(inputs[i-1],state)
        z,state=net.step(q,state)
        y=r.selected(z)[1]
        faults=torch.where(faults.eq(0)&y.ne(actual[i-1]),i,faults)
        return net.body.response(z,mode),state,faults,y
    def show(name,i,state,here,faults,y):
        logits,tail=net.ask(state)
        answers=r.selected(logits)[1]
        rows.append(dict(branch=name,leg=i,station=c.code(y.tolist()),answer=c.code(answers.tolist()),
                 mistake=s.flat([s.ALPHABET[x]for x in faults.tolist()]),before=g.digest((state,here)),
                 after=g.digest((tail,here)),scores=g.digest(logits)))
        return tail
    state=None
    faults=zero
    for i in range(1,33):
        here,state,faults,y=leg(i,here,state,faults)
        if i in s.LEVELS:show("travel",i,state,here,faults,y)
        if i==4:saved=(here,state,faults,y)
    for name in s.BRANCHES[1:]:
        here,(a,m),faults,y=saved
        if name=="sham":m=m.flip(0).flip(0)
        elif name=="donor":m=m.view(-1,23,32).roll(-1,1).reshape(-1,32)
        elif name=="clear":m=torch.zeros_like(m)
        state=show(name,4,(a,m),here,faults,y)
        for i in range(5,33):here,state,faults,y=leg(i,here,state,faults)
        show(name,32,state,here,faults,y)
    return dict(answers=rows,scores=list(s.split(rows,{})))


@torch.no_grad()
def evaluate(net,reverse):
    older=[]
    for name,data in zip(c.SETS,c.deck(),strict=True):
        z,_=net(torch.tensor([[a+1,b+24,47]for a,b,y in data]))
        y=r.selected(z)[1].tolist()
        older.append(dict(split=name,answers=c.code(y),correct=sum(g==b[2]for g,b in zip(y,data,strict=True))))
    tests={mode:travel(net,mode)for mode in (reversed(s.TYPES)if reverse else s.TYPES)}
    return dict(old=older,tests=tests,model=g.digest(net.state_dict()))


def run(home,i,f,a,phase):
    start=time.monotonic()
    assert shutil.disk_usage(home).free>17*2**30 and not any((p/".git").exists()for p in (home,*home.parents))
    d=site(home,i,f,a)
    d.mkdir(parents=True,exist_ok=True)
    net,opt,cfg=create(home,i,f,a)
    x,y=class_batch()
    dest=d/(phase+".json")
    if dest.is_file():
        assert g.read(dest)["config"]==cfg
        return
    cfg_ok=verify(net,x)
    if phase=="fit":
        steps=[]
        for j in (s.STEPS,100):
            if (d/f"step{j}.json").is_file():
                steps=r.resume(d,cfg,net,opt,j)
                break
        offset=len(steps)
        for j in range(offset+1,s.STEPS+1):
            steps.append(update(net,opt,x,y,j))
            if j in (100,s.STEPS):r.save(d,cfg,net,opt,steps)
        doc=dict(rows=steps,initial=offset)
        brief=steps[-1]
    else:
        assert phase in ("exam","repeat")
        fit=g.read(d/"fit.json")
        assert cfg==fit["config"]and cfg_ok==fit["parity"]
        steps=r.resume(d,cfg,net,opt,100)
        for j in range(101,111):steps.append(update(net,opt,x,y,j))
        assert steps==fit["rows"][:110]and r.resume(d,cfg,net,opt,s.STEPS)==fit["rows"]
        val=evaluate(net.eval(),phase=="repeat")
        if phase=="repeat":assert val==g.read(d/"exam.json")["proof"]
        doc=dict(proof=val)
        brief=[(k,row["branch"],row["through"],row["origin"],row["both"])for k,v in val["tests"].items()
              for row in v["scores"]if row["leg"]==32 and row["branch"]in ("travel","ask")]
    assert g.digest(net.body.state_dict())==cfg["base"]
    duration=time.monotonic()-start
    g.save(dest,dict(config=cfg,parity=cfg_ok,duration=duration,**doc))
    print("ANCHORLINE",i,f,a,phase,round(duration,2),brief,flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for case in sys.argv[3:]:
        seed,fam,name=case.split("/")
        run(Path(sys.argv[1]),int(seed),fam,name,sys.argv[2])
