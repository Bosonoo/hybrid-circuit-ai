"""Branch a verified pre-contact bank. The learner sees only the same messages and its own state."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import organist_fit as fit
import organist_exam as order
import crosscheck_run as ref
import handover_run as prior
from handover_run import examine,prepare
from organist_fit import (torch,cell,setup,save,read,sha,pin,guard,place,fingerprint,ARMS)
from pilothouse_cell import separate
from pilothouse_run import examiner
from crosscheck_run import lab,identity,grouped,sim

STAMP="1ba0078aa4ed07f22d36130a93c053018bce7a3747b3c0fb8cac927fa8ee9f48"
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
    controls=[lab.sealed(prior.place(h,i)/(p+".json"))for p in ("exam","repeat")]
    assert controls[0]["proof"]==controls[1]["proof"]
    control=controls[0]["proof"]["cfg"]["net"]
    assert all(control[z]["weights"]==links[k]["weights"]for k,z in (("control","complete"),("direct","direct")))
    meta=dict(anchor=controls[0]["digest"],previous=sha(Path(prior.__file__)),pack=cfg["pack"],parent=a["digest"],deck=STAMP,seed=i,net=links,code=sha(Path(__file__)),
              config=pin(fit.code()),exam=sha(Path(order.__file__)),engine=str(torch.__version__))
    return meta,models,a["proof"]["items"]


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
            readings[a]=examine(author,replies[a],replies["direct"],False,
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
            if len(data)%4==0:print("ORGANIST",i,phase,j,round(time.monotonic()-start,1),flush=True)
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
    print("ORGANIST",i,phase,pin(result),round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
