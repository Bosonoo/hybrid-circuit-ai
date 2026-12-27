"""MEETPOINTR. Preserve the exact earlier traveller and the answer path."""
import sys,time,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import meetpoint_run as original
from meetpoint_run import prior,old,g,r,c,torch,F,class_batch
import test_meetpointr_public as s


def site(h,i,f,a):
    assert i in (1,2,3) and f in s.FAMILIES and a in s.ARMS
    return h/f"v2meetpointr{i}"/f/a


def create(h,i,f,a):
    gate,lesson=a.split("_")
    net,opt,cfg=original.create(h,i,f,gate)
    run=original.site(h,i,f,gate)
    before=g.read(run/"repeat.json")
    assert before["proof"]==g.read(run/"exam.json")["proof"]and cfg==before["config"]
    extra={k:g.sha(Path(__file__).with_name(k+".py"))for k in ("test_meetpointr_public","meetpointr_run")}
    net.lesson=lesson
    cfg=dict(cfg,files=dict(cfg["files"],**extra),arm=a,earlier=cfg["exam"],exam=c.seal(s.cases()),
             prior=g.sha(run/"repeat.json"))
    return net,opt,cfg


def detached(z):
    if z is None:return None
    if torch.is_tensor(z):return z.detach()
    assert isinstance(z,(list,tuple))
    return type(z)(detached(v)for v in z)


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
        if k==after:
            state=net.note(state,bit,prop)
            early,reply=net.ask(state)
            if net.lesson=="cut":state=detached(reply)
            if net.lesson=="through":state=reply
    q,_ = net.ask(state)
    question=F.cross_entropy(q,wanted)
    if after:question=.5*(question+F.cross_entropy(early,wanted))
    loss = .5*(torch.stack(cost).mean()+question)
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
               meeting=int((r.selected(q)[1]==wanted).sum()),out=out,drive=drive,verb=verb,
               first=int((r.selected(early)[1]==wanted).sum())if after else -1)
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
    baseline=original.evaluate(net,reverse)
    assert baseline["old"]==older
    return dict(old=older,tests=tests,previous=baseline["tests"],model=baseline["model"])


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
    print("MEETPOINTR",i,f,a,phase,round(duration,2),brief,flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for case in sys.argv[3:]:
        seed,fam,name=case.split("/")
        run(Path(sys.argv[1]),int(seed),fam,name,sys.argv[2])
