"""LOOM fitting on tied lexical contacts of an immutable OPEN writer. Local CPU."""
from pathlib import Path
import itertools,math,time,sys,shutil,os,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loom_world as case
import loom_cell as m
import seafold_wire as wire
from worldschool_balance import encoder
from grover_run import save,read,sha,digest,torch,F

PINS=("e6c8471a7fa65b75728dc07a7d1b2b460aa935a23263f58ec2756e5efd11efe3",
      "059780d04bde400a0fd8a505d5466f8bb7f488562381f7f432a75311a1e06ae2",
      "79124334f49ba274a0490a68cd58ae9c824cabbac1474f98213005d046697de2")


def scripts():
    return {n:sha(Path(__file__).with_name(n+".py"))for n in
            ("loom_cell","loom_world","loom_train","blueleaf_cases","grover_run","worldschool_balance")}


def folder(h,i,arm):
    assert i in (1,2,3)and arm in m.VARIANTS
    assert h==h.resolve()and h.is_dir()and not any((q/".git").exists()for q in (h,*h.parents))
    return h/f"v2loom{i}"/arm


def guard(d,start):
    if time.monotonic()-start>=4*3600 or shutil.disk_usage(d).free<=17*2**30:
        raise RuntimeError("LOOM time or trial space")


def setup(src,i,device="cpu",cache=True):
    assert i in (1,2,3)and device in ("cpu","cuda")
    loc=src/f"v2seafoldcourse{i}"
    info=wire.prepare(loc,device)
    h=wire.PARENTS[i-1]
    assert info["seed"]==i and info["weights"]==h==wire.digest(src/f"v2seafoldapproved{i}"/"accepted.f32")
    parent=wire.build(loc,info,device,False).eval().requires_grad_(False)
    assert wire.flat(parent)==h
    surface=m.Surface(parent.embedding.weight,encoder(src),cache)
    return parent,surface


def new(s,i,arm):
    torch.manual_seed(53111+79*i)
    learner=m.Floor(arm,s.book)
    opt=torch.optim.Adam(learner.parameters(),lr=.003,foreach=False)
    stages={p:case.heldout(i,p)for p in case.TAGGED}
    pin=case.old.digest(stages)
    assert pin==PINS[i-1] and case.STEPS==2048 and case.BATCH==48
    words=[w for part in (*case.VOCAB,*case.FRESH)for w in part]
    wanted=s.desired(words)
    assert wanted.eq(3).sum()==len(words)
    assert torch.unique(torch.stack([s.word(w)[m.BODY:m.BODY+m.ADDR]for w in words]),dim=0).size(0)==len(words)
    cfg=dict(seed=i,arm=arm,base=wire.PARENTS[i-1],base_n=wire.AMOUNT,initial=digest(learner.state_dict()),
        active=sum(v.numel()for v in learner.parameters()),code=scripts(),sites=pin,
        steps=case.STEPS,batch=case.BATCH,rate=.003,clip=1.,decay=0.,rng=53111+79*i,
        state=m.ADDR*m.VALUE,spelling=digest(s.book),engine=str(torch.__version__))
    assert 0<cfg["active"]<35000
    return learner,opt,cfg


def step(floor,opt,s,i,j,pools):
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
    loss=spell+routing+initial
    loss.backward()
    g=torch.nn.utils.clip_grad_norm_(floor.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    right=((output.argmax(2)==truth)|(truth<0)).all(1)
    row=dict(step=j,digest=case.old.digest(data),loss=float(loss.detach()),grad=float(g),
             words=int(right.sum()),hush=int((m0[:,:3].argmax(1)==1).sum()),
             decisions=int((m1[:,:3].argmax(1)==modes).sum()),active=int(use.sum()),
             targets=int((truth>=0).sum()),references=int((modes==0).sum()))
    if j==1 or 100<=j<=110 or j==case.STEPS:
        row.update(inputs=digest((statements,questions)),model=digest(floor.state_dict()),
                   opt=digest(opt.state_dict()),out=digest((mem,m0,m1,answer,q)))
    return row


def checkpoint(d,floor,opt,config,rows,at):
    assert len(rows)==at and at in (100,case.STEPS)
    f=d/f"step{at}.pt"
    doc=dict(params=floor.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
             config=config,tape=rows,step=at)
    if f.exists():
        assert digest(torch.load(f,map_location="cpu",weights_only=True))==digest(doc)
    else:save(f,doc)
    pin=dict(file=sha(f),step=at,config=case.old.digest(config),
             model=digest(doc["params"]),optimizer=digest(doc["optimizer"]),tape=case.old.digest(rows))
    receipt=f.with_suffix(".json")
    if receipt.exists():assert read(receipt)==pin
    else:save(receipt,pin)


def restore(d,floor,opt,cfg,at):
    f=d/f"step{at}.pt"
    mark=read(f.with_suffix(".json"))
    assert mark["step"]==at and mark["file"]==sha(f)and mark["config"]==case.old.digest(cfg)
    record=torch.load(f,map_location="cpu",weights_only=True)
    assert record["step"]==at and record["config"]==cfg and case.old.digest(record["tape"])==mark["tape"]
    floor.load_state_dict(record["params"],strict=True)
    assert digest(floor.state_dict())==mark["model"]==record["tape"][-1]["model"]
    opt.load_state_dict(record["optimizer"])
    assert digest(opt.state_dict())==mark["optimizer"]==record["tape"][-1]["opt"]
    torch.set_rng_state(record["rng"])
    return record["tape"]


def run(src,out,i,arm,phase):
    t0=time.monotonic()
    d=folder(out,i,arm)
    assert phase in ("pre","fit")
    guard(out,t0)
    d.mkdir(parents=True,exist_ok=True)
    parent,s=setup(src,i)
    model,opt,cfg=new(s,i,arm)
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
        r=step(model,opt,s,i,j,pools)
        rows.append(r)
        if j in (100,case.STEPS):
            guard(out,t0)
            checkpoint(d,model,opt,cfg,rows,j)
        if j==110 and not pilot:assert rows==pre["tape"]
        if j%256==0 or j in (1,100,110):
            guard(out,t0)
            print(i,arm,j,round(r["loss"],4),r["words"],r["decisions"],round(time.monotonic()-t,2),flush=True)
    sec=time.monotonic()-t
    upper=sec/110*case.STEPS*1.25+120 if pilot else pre["projected"]
    assert wire.flat(parent)==cfg["base"] and all(p.grad is None for p in parent.parameters())
    guard(out,t0)
    save(path,dict(config=cfg,tape=rows,projected=upper,allow=int(upper<=4*3600),
                   seconds=sec,elapsed=time.monotonic()-t0,reload=0 if pilot else 10))
    if pilot:
        print("LOOM forecast",i,arm,cfg["active"],round(upper,1),flush=True)
        assert upper<=4*3600


def test(src):
    case.verify()
    for i in (1,2,3):
        net,s=setup(src,i)
        arm="joint"
        learner,opt,cfg=new(s,i,arm)
        second,_,a=new(s,i,"pool")
        assert a["initial"]==cfg["initial"] and a["active"]==cfg["active"]
        stories=case.heldout(i,"known")[:12]
        account=[r[0][0]for r in stories]
        question=[r[1][0]for r in stories]
        seen=s.lines(account)
        q=s.lines(question)
        assert torch.equal(q[0][0],q[0][2])
        empty=learner.initial(len(stories))
        addr,prob,query,modes=learner.activity(seen)
        bound=learner.deposit(addr,prob,seen[1])
        reference=torch.zeros_like(bound)
        for j in range(addr.shape[1]):
            for k in range(addr.shape[1]):
                x=addr[:,j,:,None]*seen[1][:,k,None,:]
                reference+=x*prob[:,j,k,None,None]
        torch.testing.assert_close(bound,reference,atol=2.e-6,rtol=1.e-5)
        with torch.no_grad():
            first=learner(empty,seen)[0]
            written,control,word,_=learner(first,q)
            later=learner(first,q,"sham")
            assert all(torch.equal(u,v) for u,v in zip((written,control,word),later[:3]))
            assert first.abs().max()<=1. and written.abs().max()<=1.
            trial=learner(first[torch.arange(len(first))^2],q)
            swapped=learner(first,q,"exchange")
            assert torch.equal(swapped[2],trial[2])and torch.equal(swapped[0],written)
            original=torch.randn(12,m.VOCAB)
            assert torch.equal(learner.propose(original,control,word,0,"writer"),original)
            words=case.NAMES+case.PLACES+case.THINGS+sum((list(unit)for unit in case.FRESH),[])
            ans=s.desired(words)
            codes=torch.stack([s.word(t)[-m.BITS*m.COUNT:] for t in words]).reshape(-1,m.COUNT,m.BITS)
            assert ((learner.spell(codes).argmax(-1)==ans)|(ans<0)).all()
            exact=learner(empty,s.lines(account,m.BOUND))
            torch.testing.assert_close(first,exact[0],atol=3.e-6,rtol=1.e-5)
        print("LOOM",i,cfg["active"],"verified OPEN, alphabet, local rule, paired intervention, bypass",flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1]=="check":test(Path(sys.argv[2]))
    else:
        h,d=map(Path,sys.argv[1:3])
        for token in sys.argv[4:]:
            i,arm=token.split("/")
            run(h,d,int(i),arm,sys.argv[3])
