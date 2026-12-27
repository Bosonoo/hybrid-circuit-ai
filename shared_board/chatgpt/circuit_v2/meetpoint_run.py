"""MEETPOINT. Update a saved meeting place during continuous independent travel."""
import sys, time, shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import anchorline_run as prior
from anchorline_run import old, g, r, c, torch, nn, F, class_batch
import test_meetpoint_public as s


def site(h,i,f,a):
    assert i in (1,2,3) and f in s.FAMILIES and a in s.ARMS
    return h/f"v2meetpoint{i}"/f/a


class Meeting(prior.Learner):
    def __init__(self,body,arm):
        super().__init__(body,arm)
        self.verb = nn.Parameter(.025*torch.randn(2,32))

    def step(self,x,previous):
        if previous is None:
            previous = (None,torch.zeros_like(x))
            if self.arm=="lag": previous += (torch.zeros_like(x),)
        state,m,*rest = previous
        u = g.b.norm(x)
        v = self.value(u).tanh()
        secondary = m if self.arm=="feedback" else rest[0] if self.arm=="lag" else v
        hold = self.hold(torch.cat((u,secondary),1)).sigmoid()
        m = hold*m+(1-hold)*v
        addition = self.read(u).sigmoid()*(4.*self.returning(m).tanh())
        z,tail,_ = self.body.step(x,state)
        z = z+F.linear(addition,self.body.body.embedding.weight[1:24])
        return z, (tail,m,u) if self.arm=="lag" else (tail,m)

    def note(self,state,verb,station):
        _,state = self.step(self.verb[verb],state)
        _,state = self.step(self.emb(station+1),state)
        return state


def create(h,i,f,a):
    body,p = old.load(h,i,f,"constant")
    torch.manual_seed(509119+i)
    net = Meeting(body,a)
    params = [v for v in net.parameters() if v.requires_grad]
    opt = torch.optim.Adam(params,lr=.01,foreach=False)
    pre = (*p["programs"],"anchorline_run","test_anchorline_public","test_meetpoint_public","meetpoint_run")
    cfg = dict(learner=f,seed=i,arm=a,source=p["source"],root=p["base"],initial=g.digest(net.state_dict()),
               practice=c.seal(s.practice()),exam=c.seal(s.cases()),total=s.STEPS,lr=.01,rng=509119+i,
               added=sum(t.numel() for t in params),state=(128 if f=="rc" else 64)+32+32*(a=="lag"),
               files={k:g.sha(Path(__file__).with_name(k+".py")) for k in pre})
    assert all(cfg["files"][k]==v for k,v in p["programs"].items()) and cfg["added"]==4257
    assert not any(v.requires_grad for v in body.parameters())
    return net,opt,cfg


def update(net,opt,x,y,j):
    opt.zero_grad(set_to_none=True)
    after,walk,proposal,flag = s.practice()[j-1]
    seq = torch.tensor(walk).T
    prop = torch.tensor(proposal)
    bit = torch.tensor(flag)
    wanted = torch.where(bit.bool(),prop,x[seq[0],0]-1)
    cost,travel,state = [],0,None
    for k,idx in enumerate(seq,1):
        z,state = net(x[idx],state)
        cost.append(F.cross_entropy(z,y[idx]))
        travel += int((r.selected(z)[1]==y[idx]).sum())
        if k==after: state = net.note(state,bit,prop)
    q,_ = net.ask(state)
    loss = .5*(torch.stack(cost).mean()+F.cross_entropy(q,wanted))
    loss.backward()
    size = torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"],1.,error_if_nonfinite=True,foreach=False)
    out,drive = float(net.returning.weight.grad.norm()),float(net.value.weight.grad.norm())
    verb = float(net.verb.grad.norm()) if after else 0.
    # Only the added return is initially zero. The message inputs also
    # affect the existing traveller directly through its fixed transition.
    if j==1:
        assert not torch.count_nonzero(net.returning.weight)
        assert out>0 and drive==0 and verb>0
    if j==2: assert drive>0 and verb>0
    assert all(v.grad is None for v in net.body.parameters())
    opt.step()
    row = dict(step=j,loss=loss.item(),norm=float(size),length=len(seq),after=after,travel=travel,
               meeting=int((r.selected(q)[1]==wanted).sum()),out=out,drive=drive,verb=verb)
    if 100<j<=110: row.update(model=g.digest(net.state_dict()),optimizer=g.digest(opt.state_dict()))
    return row


@torch.no_grad()
def travel(net,mode):
    cases = s.cases()
    true = torch.tensor(s.expected()[0])
    rows = []
    def start(copies):
        n = len(cases)*copies
        stations,left,right = (torch.tensor(z).repeat_interleave(copies) for z in list(zip(*cases))[:3])
        cmds = torch.tensor([z[-1] for z in cases]).T.repeat_interleave(copies,1)
        road = net.emb(stations+1)
        forms = torch.arange(n)%4
        state = None
        misses = torch.zeros_like(stations)
        for j in range(1,33):
            road,state,misses,y = leg(road,state,misses,j,copies,cmds)
            if copies==1:
                if j==32: show("ordinary",j,state,road,misses,y)
                continue
            if j==4:
                state = net.note(state,forms//2,left)
                state = show("ask",j,state,road,misses,y)
            if j==12:
                state = net.note(state,forms%2,right)
                return state,road,misses,y,cmds

    def leg(road,state,misses,j,copies,cmds):
        _,state = net.step(road,state)
        _,state = net.step(net.emb(cmds[j-1]+24),state)
        z,state = net.step(net.emb(torch.full_like(misses,47)),state)
        y = r.selected(z)[1]
        misses = torch.where(misses.eq(0) & y.ne(true[:,j-1].repeat_interleave(copies)),j,misses)
        return net.body.response(z,mode),state,misses,y

    def show(name,j,state,road,misses,y):
        z,tail = net.ask(state)
        answers = r.selected(z)[1]
        rows.append(dict(branch=name,step=j,place=c.code(y.tolist()),answer=c.code(answers.tolist()),
                         mistake=s.compress(misses.tolist()),before=g.digest((state,road)),
                         after=g.digest((tail,road)),scores=g.digest(z)))
        return tail

    start(1)
    (base,m,*rest),current,early,at,orders = start(4)
    rev = torch.arange(len(m))^1
    for branch in s.BRANCHES[1:]:
        new = m
        if branch=="donor": new = m[rev]
        if branch=="sham": new = m[rev][rev]
        if branch=="clear": new = torch.zeros_like(m)
        state = show(branch,12,(base,new,*rest),current,early,at)
        road,fault = current,early
        for j in range(13,33):
            road,state,fault,y = leg(road,state,fault,j,4,orders)
        show(branch,32,state,road,fault,y)
    return dict(answers=rows,panels=s.examine(rows,{}))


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
    cfg_ok=prior.verify(net,x)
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
        brief=[(k,row["branch"],row["through"],row["meeting"],row["complete"])for k,v in val["tests"].items()
              for row in v["panels"]if row["step"]==32 and row["branch"]in ("ordinary","ask") and row["order"]=="all"]
    assert g.digest(net.body.state_dict())==cfg["root"]
    duration=time.monotonic()-start
    g.save(dest,dict(config=cfg,parity=cfg_ok,duration=duration,**doc))
    print("MEETPOINT",i,f,a,phase,round(duration,2),brief,flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for case in sys.argv[3:]:
        seed,fam,name=case.split("/")
        run(Path(sys.argv[1]),int(seed),fam,name,sys.argv[2])
