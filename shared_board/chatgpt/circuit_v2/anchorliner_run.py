"""ANCHORLINER. Preserve the answer path during training instead of restoring it."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import anchorline_run as original
from anchorline_run import old,g,c,r,F,torch,class_batch,verify
import test_anchorliner_public as s


def site(h,i,f,a):
    assert i in (1,2,3) and f in s.FAMILIES and a in s.ARMS
    return h/f"v2anchorliner{i}"/f/a


def create(h,i,f,a):
    net,opt,cfg=original.create(h,i,f,"feedback")
    run=original.site(h,i,f,"feedback")
    before=g.read(run/"repeat.json")
    assert before["proof"]==g.read(run/"exam.json")["proof"] and before["config"]==cfg
    assert g.digest(net.state_dict())==cfg["initial"]
    files=("test_farecheck_public","test_anchorliner_public","anchorliner_run")
    code={k:g.sha(Path(__file__).with_name(k+".py")) for k in files}
    cfg=dict(cfg,code=dict(cfg["code"],**code),arm=a,paths=c.seal(s.histories()),prior=g.sha(run/"repeat.json"))
    net.lesson=a
    return net,opt,cfg


def update(net,opt,x,y,j):
    opt.zero_grad(set_to_none=True)
    seq=torch.tensor(s.practice()[j-1]).T
    state=None
    target=x[seq[0],0]-1
    cost,asks=[],[]
    hits,first=0,-1
    for k,idx in enumerate(seq,1):
        z,state=net(x[idx],state)
        cost.append(F.cross_entropy(z,y[idx]))
        hits+=int((r.selected(z)[1]==y[idx]).sum())
        if k==len(seq)//2:
            probe,after=net.ask(state)
            first=int((r.selected(probe)[1]==target).sum())
            asks.append(F.cross_entropy(probe,target))
            if net.lesson=="through":state=after
    q,_=net.ask(state)
    asks.append(F.cross_entropy(q,target))
    risk=.5*(torch.stack(cost).mean()+torch.stack(asks).mean())
    risk.backward()
    size=torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"],1.,error_if_nonfinite=True,foreach=False)
    influence=float(net.returning.weight.grad.norm())
    entry=float(net.value.weight.grad.norm())
    if j==1:assert influence>0 and entry==0
    if j==2:assert entry>0
    assert all(v.grad is None for v in net.body.parameters())
    opt.step()
    row=dict(step=j,loss=risk.item(),norm=float(size),drive=entry,output=influence,earlier=first,
             answers=int((r.selected(q)[1]==target).sum()),count=hits,length=len(seq))
    if 100<j<=110:
        row.update(model=g.digest(net.state_dict()),optimizer=g.digest(opt.state_dict()))
    return row


@torch.no_grad()
def challenge(net,mode,reverse):
    start,commands,actual=s.histories()
    first=torch.tensor(start)
    orders=[net.emb(torch.tensor(x)+24)for x in commands]
    q=net.emb(torch.full_like(first,47))
    true=[torch.tensor(v) for v in actual]
    packed={}
    for branch in (reversed(s.SCHEDULES) if reverse else s.SCHEDULES):
        state=None
        road=net.emb(first+1)
        wrong=torch.zeros_like(first)
        records=[]
        for k in range(1,33):
            _,state=net.step(road,state)
            _,state=net.step(orders[k-1],state)
            logits,state=net.step(q,state)
            here=r.selected(logits)[1]
            wrong=torch.where(wrong.eq(0)&here.ne(true[k-1]),k,wrong)
            road=net.body.response(logits,mode)
            if k in s.SCHEDULES[branch]:
                query,state=net.ask(state)
                answers=r.selected(query)[1]
                records.append(dict(branch=branch,leg=k,station=c.code(here.tolist()),
                  answer=c.code(answers.tolist()),mistake=s.b.flat([s.b.ALPHABET[v]for v in wrong.tolist()]),
                  after=g.digest((state,road)),scores=g.digest(query)))
        packed[branch]=records
    out=[v for branch in s.SCHEDULES for v in packed[branch]]
    return dict(answers=out,measured=list(s.timeline(out,{})))


def evaluate(net,reverse):
    saved=original.evaluate(net,reverse)
    saved["fresh"]={m:challenge(net,m,reverse) for m in (s.TYPES[::-1] if reverse else s.TYPES)}
    return saved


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
        brief=[(k,v["schedule"],v["answer"],v["travel"],v["complete"])
               for k in s.TYPES for v in val["fresh"][k]["measured"] if v["leg"]==32]
    assert g.digest(net.body.state_dict())==cfg["base"]
    duration=time.monotonic()-start
    g.save(dest,dict(config=cfg,parity=cfg_ok,duration=duration,**doc))
    print("ANCHORLINER",i,f,a,phase,round(duration,2),brief,flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for case in sys.argv[3:]:
        seed,fam,name=case.split("/")
        run(Path(sys.argv[1]),int(seed),fam,name,sys.argv[2])
