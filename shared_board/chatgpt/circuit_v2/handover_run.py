"""Branch a verified pre-contact bank. The learner sees only the same messages and its own state."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import handover_fit as fit
import handover_exam as order
import crosscheck_run as ref
from handover_fit import (torch,cell,setup,save,read,sha,pin,guard,place,fingerprint,ARMS)
from pilothouse_cell import separate
from pilothouse_run import examiner
from crosscheck_run import lab,identity,grouped,sim

STAMP="1ef60105208efb3c9bdfb49b51d7c4bd119041c7645f166ada4a26374b16eca3"
CALIBRATION=(0,9,18)


def stamp(h,i):
    assert order.audit(i)==STAMP
    assert fit.STAMP[i-1]==pin(order.cases.audit(i))
    cfg,_=ref.settings(h,i)
    d=ref.place(h,i)
    a,b=[lab.sealed(d/(phase+".json")) for phase in ("exam","repeat")]
    assert a["proof"]==b["proof"] and a["proof"]["cfg"]==cfg
    models={}
    links={}
    for k in ARMS:
        m,source=fit.load(h,i,k)
        assert not m.training and not any(p.requires_grad for p in m.parameters())
        models[k]=m
        links[k]=dict(weights=fingerprint(m.state_dict()),record=pin(source))
    assert len({s["weights"]for s in links.values()})==len(models)
    meta=dict(pack=cfg["pack"],parent=a["digest"],deck=STAMP,seed=i,net=links,code=sha(Path(__file__)),
              config=pin(fit.code()),exam=sha(Path(order.__file__)),engine=str(torch.__version__))
    return meta,models,a["proof"]["items"]


def prepare(author,reference,i,j,step):
    """Reconstruct in the original order inside a history, reversing the order of independent visits."""
    saved={}
    for n in [n for n,q in enumerate(order.before.deck(i))if q["j"]==j][::step]:
        x=order.before.deck(i)[n]
        init=author.net.floor.initial(1)
        state=init,ref.desk.cell.empty(init)
        before=reference[n]
        assert before["n"]==n
        for k,((_,text),expected)in enumerate(zip(x["turns"],before["history"],strict=True)):
            previous=fingerprint(state)
            got,after=ref.signal(author,text,state)
            assert got==expected and fingerprint(state)==previous
            saved[n,k]=(state[0],expected)
            state=after
    return saved


def classify(author,models,text,bank,step):
    # No identifiers, previous role, examiner annotations, or the evaluation answer.
    layer=author.net.threader
    seen=author.surface.lines([text])
    old,_=separate(bank)
    observations=cell.observe(layer,seen,old)
    outputs={}
    def quality(x):return author.finish(x).squeeze(-1)
    for a in ARMS[::step]:
        outputs[a]=cell.retrieve(models[a],quality,observations,old,seen)
    return outputs


def examine(author,response,baseline,locked,i,j,y,prior):
    # Each answer and all six reads have been computed before any of this scoring.
    a,rank,site,address,tape,strength,hops,spent,code=response
    diff=float(((a[:,2]-a[:,3])-(baseline[0][:,2]-baseline[0][:,3])).abs().item())
    if locked:
        assert torch.equal(rank,baseline[1])and torch.equal(site,baseline[2])
        assert all(torch.equal(response[k],baseline[k])for k in (3,4,5))
        assert diff<=.00001
    selected,marker,where=a.argmax().item(),rank.argmax().item(),site.argmax().item()
    prob=a.exp()[0].tolist()
    if prior is not None:
        assert prob==prior["prob"] and strength[0].tolist()==prior["quality"]
        assert (selected,marker,where,hops.item())==tuple(prior[k]for k in ("order","rank","site","depth"))
    count=int(hops.item())
    if y>=2:
        expected,depth=order.target(i,j,y)
        contrary,_=order.target(i,j,5-y)
        scores=author.net.floor.spell(code[:,64:].reshape(6,32))
        gap=min(examiner(author,scores,expected)["gap"])
        rival=min(examiner(author,scores,contrary)["gap"])
        assert min(gap,rival)<=1.e-6
    else:
        gap=rival=depth=0
    return dict(selected=selected,cue=marker,site=where,read=tape.size(1),depth=count,logical=int(spent.item()),
                expected=depth,inner=int(gap>1.e-6),opposite=int(rival>1.e-6),gap=round(1.e6*gap),
                margin=round(1.e6*float((a[:,2]-a[:,3]).item())),drives=pin(prob),
                shift=round(1.e9*diff),mass=round(1.e6*sum(prob[2:])),silent=round(1.e6*prob[1]))


def trial(author,models,reference,i,j,step):
    saved=prepare(author,reference,i,j,step)
    before=fingerprint(saved)
    plan=order.schedule(i,j)
    entries=[None]*len(plan)
    for idx in range(len(plan))[::step]:
        group,n,k,text,y,pos=plan[idx]
        if group=="history":bank,prior=saved[n,k]
        elif group=="purpose":
            bank=saved[n,1][0]
            prior=reference[n]["extra"]["values"][k]
        else:
            assert order.before.deck(i)[n]["turns"][-4][0]=="route"
            bank=saved[n,len(order.before.deck(i)[n]["turns"])-4][0]
            prior=None
        replies=classify(author,models,text,bank,step)
        readings={}
        for a in ARMS:
            readings[a]=examine(author,replies[a],replies["direct"],a in ("restricted","paired"),
                                i,j,y,prior if a=="direct"else None)
        entries[idx]=dict(bank=fingerprint(bank),query=pin(text),responses=readings)
    assert fingerprint(saved)==before
    return dict(j=j,before=before,records=entries)


@torch.no_grad()
def run(h,i,phase):
    start=time.monotonic()
    d=place(h,i)
    guard(d,start,20*2**20)
    cfg,models,reference=stamp(h,i)
    actor,source=grouped(lambda:lab.load(h,i,"returning","joint"))
    assert source["sha"]==cfg["pack"]
    author=actor.author
    assert fingerprint(author.command.state_dict())==cfg["net"]["direct"]["weights"]
    base=identity(actor)
    assert phase in ("check","exam","repeat")
    step=-1 if phase=="repeat"else 1
    ids=list(CALIBRATION)if phase=="check"else list(range(24))
    data={}
    with sim.model.routed(author.net,"slow"):
        for j in ids[::step]:
            data[j]=trial(author,models,reference,i,j,step)
            guard(d,start,20*2**20)
            if len(data)%4==0:print("HANDOVER",i,phase,j,round(time.monotonic()-start,1),flush=True)
    assert identity(actor)==base
    assert all(cfg["net"][a]["weights"]==fingerprint(m.state_dict())for a,m in models.items())
    result=dict(cfg=cfg,accounts=[data[j]for j in ids])
    if phase!="check":
        assert lab.sealed(d/"check.json")["proof"]==dict(cfg=cfg,accounts=[data[j]for j in CALIBRATION])
    if phase=="repeat":assert lab.sealed(d/"exam.json")["proof"]==result
    dest=d/f"{phase}.json"
    assert dest==dest.resolve()
    guard(d,start,20*2**20)
    if not dest.exists():save(dest,dict(proof=result,digest=pin(result),seconds=time.monotonic()-start))
    assert lab.sealed(dest)["proof"]==result
    print("HANDOVER",i,phase,pin(result),round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
