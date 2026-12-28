"""JOINERY. Autonomous VIGNETTE replay with the calibrated two control rows in place."""
from pathlib import Path
import sys,time,copy
sys.path.insert(0,str(Path(__file__).resolve().parent))
import vignette_run as base
from vignette_run import pin,deck,DECK,torch,fit,original,simulate,sha,save,read,fingerprint,prompts,LIMIT,rows
import joinery_run as study
from joinery_fit import ARMS,digest

ROOT="v2joinerylive28"


def code():
    return {**study.code(),**base.code(),"joinery_live":sha(Path(__file__))}


def folder(h,i,a):
    assert i in (1,2,3)and a in ARMS and h==h.resolve()
    p=h/ROOT/str(i)/a
    assert p==p.resolve()and not any((q/".git").exists()for q in (p,*p.parents))
    return p


@torch.no_grad()
def load(h,out,i,a,reference):
    fresh=study.packet(h,i,a,"repeat")
    x,y=[read(v)for v in (study.packet(h,i,a,"exam"),fresh)]
    assert x["proof"]==y["proof"]and x["stamp"]==y["stamp"]==pin(y["proof"])
    meta=y["proof"]
    assert meta["scripts"]==study.code()
    t,weights=base.load(h,out,i,"quick",reference)
    comparison,=[r for r in rows("runs","vignette")if r["arm"]=="quick"and r["seed"]==i]
    assert all(comparison[k]==v for k,v in weights.items())
    old=t.net.writer.goal.filter.cell
    snapshot=copy.deepcopy(old).cpu()
    before=digest(snapshot.state_dict())
    assert before==weights["body"]
    offset_record,=[r for r in rows("runs","joinery")if r["arm"]==a and r["seed"]==i]
    assert offset_record["exam"]==x["stamp"]and sha(fresh)==offset_record["replay"]
    path=study.fit.folder(h,i,a)
    cfg=read(path/"fit.json")["cfg"]
    extra,_,fit_info=study.fit.load(h,i,a,cfg["input"])
    assert fit_info["mark"]["hash"]==meta["read"]and cfg["input"]["storage"]==before
    assert cfg["input"]["parent"]==meta["parent"]and pin(cfg)==meta["course"]
    changed=study.fit.apply_rows(snapshot,extra)
    assert digest(changed.state_dict())==meta["retuned"]
    addresses=[p.data_ptr()for p in old.parameters()]
    old.load_state_dict(changed.state_dict(),strict=True)
    assert addresses==[p.data_ptr()for p in old.parameters()]
    assert torch.equal(old.control.weight.cpu(),changed.control.weight)
    assert not any(p.requires_grad for p in t.net.parameters())
    assert sum(p.numel()for p in t.net.parameters())==52723247
    model=fingerprint(t.net.state_dict())
    assert model!=weights["model"]
    weights.update(model=model,parent=comparison["model"],offset=meta["read"],changed=meta["retuned"],course=meta["course"])
    # Ensure the captured kernels use the in-place change.
    ck=t.clock
    test=tuple(tuple(v.clone()for v in u)for u in ck.init)
    test[-2][2].fill_(1.)
    test[-2][4].fill_(.5)
    test[-2][5][:,:32].fill_(.4)
    ck.current.zero_()
    ck.x.fill_(11)
    ck.buf.copy_(base.cell.pack(test))
    expectation=base.cell.voltage(t.net.writer,ck.x,ck.current,12,test)
    observed=ck.one()
    assert torch.equal(observed,torch.cat((expectation[0][:,0],base.cell.pack(expectation[1])),1))
    ck.buf.copy_(base.cell.pack(ck.init))
    ck.x.fill_(1)
    return t,weights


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
    earlier=prompts.record(t,reverse,watch)
    data=simulate(t,'quick',reverse,watch)
    assert fingerprint(t.net.state_dict())==weights["model"]
    proof=dict(seed=i,arm=a,model=weights,earlier=earlier,data=data,deck=DECK,limit=LIMIT,
               steps=t.clock.ticks-start,scripts=code(),engine=str(torch.__version__))
    if reverse:assert proof==read(target/"exam.json")["proof"]
    watch()
    stamp=pin(proof)
    save(loc,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-begin,
                  peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("JOINERYLIVE",i,a,phase,proof["steps"],stamp[:12],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:
        for arm in (ARMS[::-1]if sys.argv[3]=="repeat"else ARMS):
            run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),arm,sys.argv[3])
