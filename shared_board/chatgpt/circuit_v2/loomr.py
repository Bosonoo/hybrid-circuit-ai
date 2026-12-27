"""LOOMR. Exactly one additional loss. No intervention during free responses."""
from pathlib import Path
import sys,os,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loom_train as base
from loom_train import case,m,wire,save,read,sha,digest,torch,F,checkpoint,restore,guard,setup
import loom_read as replay

LESSONS=("depth","permuted")


def folder(out,i,arm):
    assert arm=="joint"
    return base.folder(out,i,arm)


def source():
    return {**replay.source(),"loomr":sha(Path(__file__))}


def new(s,i,arm,course):
    assert arm=="joint"and course in LESSONS
    a,b,c=base.new(s,i,arm)
    return a,b,dict(**c,extra_label=course,label_rng=493027+13*i,lesson_code=source())


def tags(course,i,j):
    # The ordering is fixed by the LOOM generator. It is used for loss only.
    y=torch.tensor([k==2 for k in case.LESSON if k<3],dtype=torch.float32)
    assert y.shape==(9,)and y.sum()==4
    if course=="permuted":
        g=torch.Generator().manual_seed(493027+13*i+3917*j)
        y=y[torch.randperm(len(y),generator=g)]
    else:assert course=="depth"
    return y.repeat_interleave(4)


def step(floor,opt,s,i,j,pools,course):
    data=case.draw(i,j,pools)
    front,ask,goal,mode=zip(*data)
    statements=s.lines(front)
    questions=s.lines(ask)
    desired=s.desired(goal)
    modes=torch.tensor(mode)
    zero=floor.initial(len(data))
    opt.zero_grad(set_to_none=True)
    mem,m0,_,_=floor(zero,statements)
    _,m1,answer,q=floor(mem,questions)
    use=modes==2
    output=floor.spell(answer[use])
    truth=desired[use]
    spell=F.cross_entropy(output.flatten(0,1),truth.flatten(),ignore_index=-100)
    routing=F.cross_entropy(m1[:,:3],modes)
    initial=F.cross_entropy(m0[:,:3],torch.ones_like(modes))
    assert torch.equal(use,torch.arange(len(data))<36)
    labels=tags(course,i,j)
    event=F.binary_cross_entropy_with_logits(m1[use,3],labels)
    loss=spell+routing+initial+event
    loss.backward()
    g=torch.nn.utils.clip_grad_norm_(floor.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    right=((output.argmax(2)==truth)|(truth<0)).all(1)
    row=dict(step=j,digest=case.old.digest(data),loss=float(loss.detach()),grad=float(g),
             words=int(right.sum()),hush=int((m0[:,:3].argmax(1)==1).sum()),
             decisions=int((m1[:,:3].argmax(1)==modes).sum()),active=int(use.sum()),
             targets=int((truth>=0).sum()),references=int((modes==0).sum()))
    row.update(depth_loss=float(event.detach()),positive=int((m1[use,3]>=0.).sum()),
               depth=int(((m1[use,3]>=0.)==tags("depth",i,j)).sum()),signals=digest(labels))
    if j==1 or 100<=j<=110 or j==case.STEPS:
        row.update(inputs=digest((statements,questions)),model=digest(floor.state_dict()),
                   opt=digest(opt.state_dict()),out=digest((mem,m0,m1,answer,q)))
    return row


def fit(src,out,i,course,phase):
    arm="joint"
    assert course in LESSONS and out.name==course
    t0=time.monotonic()
    d=folder(out,i,arm)
    assert phase in ("pre","fit")
    guard(out,t0)
    d.mkdir(parents=True,exist_ok=True)
    parent,s=setup(src,i)
    model,opt,cfg=new(s,i,arm,course)
    path=d/(phase+".json")
    if path.exists():
        assert read(path)["config"]==cfg
        print("checked existing",i,arm,phase)
        return
    pilot=phase=="pre"
    if pilot:
        rows=[]
    else:
        pre=read(d/"pre.json")
        assert pre["config"]==cfg and pre["allow"]==1 and pre["projected"]<=4*3600
        rows=restore(d,model,opt,cfg,100)
        assert rows==pre["tape"][:100]
    pools=case.course(i)
    t=time.monotonic()
    for j in range(len(rows)+1,(110 if pilot else case.STEPS)+1):
        r=step(model,opt,s,i,j,pools,course)
        rows.append(r)
        if j in (100,case.STEPS):
            guard(out,t0)
            checkpoint(d,model,opt,cfg,rows,j)
        if j==110 and not pilot:assert rows==pre["tape"]
        if j%256==0 or j in (1,100,110):
            guard(out,t0)
            print("LOOMR",i,course,j,round(r["loss"],4),r["words"],r["decisions"],round(time.monotonic()-t,2),flush=True)
    sec=time.monotonic()-t
    upper=sec/110*case.STEPS*1.25+120 if pilot else pre["projected"]
    assert wire.flat(parent)==cfg["base"] and all(p.grad is None for p in parent.parameters())
    guard(out,t0)
    save(path,dict(config=cfg,tape=rows,projected=upper,allow=int(upper<=4*3600),
                   seconds=sec,elapsed=time.monotonic()-t0,reload=0 if pilot else 10))
    if pilot:
        print("LOOMR forecast",i,course,cfg["active"],round(upper,1),flush=True)
        assert upper<=4*3600


def load(out,s,i,kind="joint"):
    d=folder(out,i,kind)
    obj,opt,cfg=new(s,i,kind,out.name)
    final=read(d/"fit.json")
    early=read(d/"pre.json")
    assert cfg["engine"].split("+")[0]==final["config"]["engine"].split("+")[0]
    cfg["engine"]=final["config"]["engine"]
    assert cfg["engine"].endswith("+cpu")
    assert cfg==early["config"]==final["config"]and early["allow"]==1 and final["reload"]==10
    assert final["tape"][:110]==early["tape"]and len(final["tape"])==case.STEPS
    assert restore(d,obj,opt,cfg,case.STEPS)==final["tape"]
    receipt=dict(config=cfg,net=digest(obj.state_dict()),fit=sha(d/"fit.json"),
                 initial=sha(d/"step100.pt"),last=sha(d/f"step{case.STEPS}.pt"))
    return obj.eval().requires_grad_(False),receipt


def place(out,i):
    assert out.name in LESSONS
    return replay.place(out,i)


def examine(c,src,out,i,phase):
    # Same clock, conversation, interventions and reverse-order replay as LOOM.
    variant="normal"
    reverse=phase=="repeat"
    start=time.monotonic()
    heat=[]
    def watch():
        heat.append(replay.status(out,start))
    watch()
    d=place(out,i)
    model,receipt=load(out,c.surface,i)
    c.modules["joint"]=model
    c.refs["joint"]=receipt
    path=d/f"{variant}_{phase}.json"
    pin=dict(seed=i,variant=variant,device_engine=str(torch.__version__),code=source(),tests=base.PINS[i-1],
             parent=wire.PARENTS[i-1],current=receipt,clock=c.clock.proof,mask=replay.freeze(c.legal),
             limit=replay.CAP)
    assert case.old.digest({k:case.heldout(i,k)for k in case.TAGGED})==pin["tests"]
    if path.exists():
        assert read(path)["proof"]["pin"]==pin
        return
    clock=c.clock.ticks
    daily=replay.old_visits(c,src,i,variant,reverse,watch)
    trial=replay.stories(c,out,i,variant,reverse,watch)
    proof=dict(pin=pin,ordinary=daily,**trial,ticks=c.clock.ticks-clock)
    if reverse:assert proof==read(d/"normal_exam.json")["proof"]
    c.assert_integrity()
    watch()
    save(path,dict(proof=proof,temperature=max(heat),peak=torch.cuda.max_memory_allocated(),
                   seconds=time.monotonic()-start))
    print("LOOMR",out.name,i,phase,wire.stamp(proof)[:16],proof["ticks"],round(time.monotonic()-start,2),flush=True)


def root(out,key):
    assert key in LESSONS
    return out/"v2loomr"/key


def main(src,out,phase,ids):
    assert out.is_dir()and src.is_dir()and os.environ["CIRCUIT_V2_HOME"]==str(out)
    assert phase in ("pre","fit","exam","repeat")
    guests={}
    for v in ids:
        number,course=v.split("/")
        i=int(number)
        assert i in (1,2,3)and course in LESSONS
        q=root(out,course)
        if phase in ("pre","fit"):
            q.mkdir(parents=True,exist_ok=True)
            fit(src,q,i,course,phase)
        else:
            if i not in guests:
                guests.clear()
                replay.status(q,time.monotonic())
                guests[i]=replay.Companion(src,out,i,())
            with torch.no_grad():examine(guests[i],src,q,i,phase)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[3]in ("pre","fit"):
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4:])
