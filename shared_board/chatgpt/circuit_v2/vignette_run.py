"""VIGNETTE. A complete unassisted visit for every request and condition."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from vignette_cases import ROOT,deck,pin,c,ARMS,PANELS,jobs
import vignette_cell as cell
from intarsia_read import (fit,voice,lab,LIMIT,torch,read,sha,save,rows,fingerprint,prompts)
import intarsia_read as parent
import bridle_run as prior
from twinlamp_run import tell,integer
from pivot_counts import strict

DECK="42cb245c951a83b370737e7d609f8cd5a3b70870e72079ac94644925473a7d5d"


def code():
    return dict(**{k:sha(Path(__file__).with_name(k+".py"))for k in
        ("vignette_run","vignette_cases","vignette_cell","twinlamp_run","pivot_counts")},
        parent=pin(parent.scripts()),reader=pin(prior.code()))


def folder(h,i,a):
    assert h==h.resolve()and i in (1,2,3)and a in ARMS and h.is_dir()
    p=h/ROOT/str(i)/a
    assert p==p.resolve()and not any((q/".git").exists()for q in (p,*p.parents))
    return p


def original(h,i):
    d=parent.path(h,i,"select")
    x,y=(read(d/(s+".json"))for s in ("exam","repeat"))
    z=x["proof"]
    assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
    base,=[r for r in rows("writers","intarsia")if r["seed"]==i and r["arm"]=="select"]
    assert base["exam"]==x["stamp"]and base["repeat"]==sha(d/"repeat.json")
    assert z["scripts"]==parent.scripts()and z["prompts"]==prompts.PIN and z["limit"]==LIMIT
    return z


def load(h,out,i,a,reference):
    # Each reader checks its own practice/weight receipts before transplant.
    training,codec,pool,meta=prior.fit.parent(h,out,i)
    change,_,fitted=prior.restore(h,i,"quick_true",meta)
    x,y=(read(prior.packet(h,i,"quick_true",p))for p in ("exam","repeat"))
    z=x["proof"]
    assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
    assert z["scripts"]==prior.code()and z["course"]==pin(fitted["cfg"])
    assert prior.digest(training.state_dict())==meta["body"]
    net,lex,s,base=fit.ready(h,out,i,"select")
    assert reference["model"]["model"]==fingerprint(net.state_dict())
    assert reference["model"]["trained"]==base["model"]
    before=net.writer.goal
    assert before.method=="both"
    assert all(codec.ids(v[2])==lex.ids(v[2])for v in deck())
    assert prior.digest(net.writer.base.embedding.weight.detach().cpu())==meta["lexicon"]
    delta=(before.contacts.weight.detach().cpu())
    same=int(prior.digest(delta)==meta["projection"])
    if a!="select":
        reader=cell.Read(training,change,a).to("cuda").eval().requires_grad_(False)
        net.writer.goal=cell.Two(before,reader).eval()
    assert not any(p.requires_grad for p in net.parameters())
    n=sum(p.numel()for p in net.parameters())
    assert n==(52721688 if a=="select"else 52723247),n
    with lab.routed(net,"slow",cut=False):
        t=cell.Authoring(net,lex,s,a,fit.PORT)
    return t,dict(n=n,width=t.clock.buf.size(1),prior=pin(reference),inputs=same,
          body=meta["body"],contact=prior.digest(delta),paired=x["stamp"],
          model=fingerprint(net.state_dict()),start=base["model"])


def observe(t,requests,name,trace):
    # These answers are used only after the account, generation and unrelated follow-up.
    pieces,tape=trace
    assert tape.isfinite().all()
    gsize=t.clock.sensor.count
    x,returned,g,r,d=tape.split((128,128,gsize,gsize,gsize),-1)
    tags=torch.zeros_like(pieces)
    for j,req in enumerate(requests):
        ids,target=c.pack(t.lex,*req[:3])
        m=len(ids)
        assert pieces[j,-m-2:].tolist()==[1,*ids,3]and not pieces[j,:-m-2].any()
        tags[j,-m-1:-1]=torch.tensor(target)
    assert not g[pieces<8].any()and (d[:,-1]>=0).all()
    assert ((g>=0)&(g<=1)&(r>=0)&(r<=1)).all()
    actual=d[:,-1]
    later=torch.cat((r[:,1:],torch.ones_like(r[:,:1])),1).flip(1).cumprod(1).flip(1)
    w=(g*later*actual[:,None]).sum(2)
    delta=((x*w.unsqueeze(2)).sum(1)/64-returned[:,-1]).abs().amax(-1)
    assert delta.max()<2.e-6,delta
    info=tell(w,tags,1)
    info.update(other=integer((w*tags.eq(2)).sum(1)),delta=integer(delta),
          level0=integer(actual[:,0]),level1=integer(actual[:,-1]),energy=integer(returned[:,-1].norm(dim=-1)),
          side=integer((g[:,:,0].sum(1))),tokens=pieces.ge(8).sum(1).tolist())
    for j in range(len(requests)):
        z=dict(panel=name,**{k:v[j]for k,v in info.items()})
        z.update(chosen=strict(z),trace=fingerprint((x[j],g[j],r[j])),
                 picked=fingerprint(returned[j,-1]))
        yield z


def simulate(t,arm,reverse,watch):
    def say(q,prev=None):return t.say(q,prev,limit=LIMIT,variant="both")
    data={}
    for block in prompts.old.order(list(range(8)),reverse):
        watch()
        copies=jobs(block)
        initial=[r[2]for r,_ in copies]
        enter,state=say(initial)
        for v in state:
            assert len(v)==12 and torch.equal(v[::4].repeat_interleave(4,0),v)
        anchor=fingerprint(state)
        tasks={}
        for name in prompts.old.order(PANELS,reverse):
            watch()
            req=[r[-1][name][j]for r,j in copies]
            exchange=arm=="donor"and name!="quiet"
            if exchange:t.net.writer.goal.filter.exchange(True)
            t.clock.enabled=True
            lines=[v[0]for v in req]
            issued,during=say(lines,state)
            t.clock.enabled=False
            trace=t.clock.track
            t.clock.track=None
            saved=fingerprint(during)
            if block==0:
                # No examiner copies. Same state and response as the measured condition.
                second,b=say(lines,tuple(z.clone()for z in state))
                assert second==issued and saved==fingerprint(b)
            if exchange:t.net.writer.goal.filter.exchange(False)
            later,done=say([r[4]for r,_ in copies],during)
            assert saved==fingerprint(during)and anchor==fingerprint(state)
            # Nothing below can affect which tokens have already been spoken.
            evidence=list(observe(t,req,name,trace))
            tasks[name]=dict(output=issued,next=later,saved=saved,final=fingerprint(done),evidence=evidence)
        data[str(block)]=dict(opening=enter,initial=anchor,tasks=tasks)
    return data


@torch.no_grad()
def run(home,out,i,a,phase):
    assert phase in ("exam","repeat")and pin(deck())==DECK
    begin=time.monotonic()
    target=folder(home,i,a)
    target.mkdir(exist_ok=True,parents=True)
    loc=target/(phase+".json")
    if loc.exists():
        d=read(loc)
        assert d["stamp"]==pin(d["proof"])and d["proof"]["scripts"]==code()
        if phase=="repeat":assert d["proof"]==read(target/"exam.json")["proof"]
        return
    temps=[]
    def watch():
        assert time.monotonic()-begin<3600
        assert sum(p.stat().st_size for p in target.parent.rglob("*")if p.is_file())<2**30
        assert torch.cuda.max_memory_allocated()<6.5*2**30
        temps.append(fit.guard(home,begin))
    watch()
    reference=original(home,i)
    t,weights=load(home,out,i,a,reference)
    start=t.clock.ticks
    reverse=phase=="repeat"
    earlier={}if a=="donor"else prompts.record(t,reverse,watch)
    if a=="select":assert earlier==reference["events"]
    data=simulate(t,a,reverse,watch)
    assert fingerprint(t.net.state_dict())==weights["model"]
    proof=dict(seed=i,arm=a,model=weights,earlier=earlier,data=data,deck=DECK,limit=LIMIT,
               steps=t.clock.ticks-start,scripts=code(),engine=str(torch.__version__))
    if reverse:assert proof==read(target/"exam.json")["proof"]
    watch()
    stamp=pin(proof)
    save(loc,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-begin,
                  peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("VIGNETTE",i,a,phase,proof["steps"],stamp[:12],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:
        for arm in (ARMS[::-1]if sys.argv[3]=="repeat"else ARMS):
            run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),arm,sys.argv[3])
