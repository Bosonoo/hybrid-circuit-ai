"""LIVEINKR. Transfer every comparison to the same earlier four paired desk drafts."""
from pathlib import Path
import copy
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import liveink_run as previous
import liveinkr_run as study
from liveink_run import task,signature,digest,read,keep,source,files

COURSES=("short","frozen","matched")
DECISIONS=("original","joint","sham")
METHODS=(("short","joint"),("frozen","joint"),("matched","sham"),("matched","original"),
         ("matched","joint"))
CODE=sorted(set((*previous.CODE,*study.CODE,"liveinkr_draft")))


def folder(h,a,i):
    return h/("v2liveinkrdraft"+a+str(i))


def config(h,a,i,load=read):
    k=previous.study.kind(a)
    j=study.folder(h,i,k)
    prior=previous.folder(h,a,i)
    assert load(prior/"restart.json")==dict(result=digest(prior/"result.json"),n=512)
    old=load(prior/"settings.json")
    assert old==dict(previous.config(h,a,i,load),torch=old["torch"])
    base=load(j/"settings.json")
    assert base==dict(study.config(h,i,k,load),torch=base["torch"])
    assert load(j/"restart.json")==study.verify(j,load(j/"result.json"))
    for arm in COURSES:
        assert load(j/(arm+".json"))["config"]==digest(j/"settings.json")
    return dict(seed=i,actor=a,course=k,original=digest(prior/"restart.json"),history=digest(j/"restart.json"),
             readings=base["display"],lock=base["lock"],mechanics=old["course"],
             modes=list(map(list,METHODS)),code=files(CODE),torch=str(torch.__version__))


def connect(h,a,i,t,actors,arm,decision):
    assert (arm,decision) in METHODS
    k=previous.study.kind(a)
    network,training=study.source(h,i,k,arm)
    # Same optical projection and same writer. The two genuine parents share
    # identical word currents but send different menu contacts on access.
    new={}
    for key in ("own","deny"):
        desk=copy.copy(actors[t,key].desk)
        old=desk.slow
        net=previous.study.Reader(network,old.mode,old.page)
        for x,y in zip(old.local.parameters(),net.local.parameters(),strict=True):
            assert torch.equal(x,y)
        if decision!="original":
            desk.cost_fit={"joint":torch.tensor(training["weights"][decision],dtype=torch.float64)}
        desk.slow=net
        new[t,key]=previous.study.prior.base.Hand(previous.cell.LiveDesk(desk))
        assert new[t,key].desk.net.writer is actors[t,key].desk.net.writer
    return new


def bridge(report,old):
    prior=next(x for x in old["summary"] if x["arm"]=="cold")
    new=next(x for x in report["summary"] if x["arm"]=="three")
    # Eligibility to spend time testing a physical loop is separate from passing.
    d=new["old_swap"]-prior["old_swap"]
    n=prior["waste"]-new["waste"]
    eligible=int(d>0 or n>=4 and new["complete"]>=prior["complete"])
    return dict(protected=d,unneeded=n,more=new["complete"]-prior["complete"],pilot=eligible)


def evaluate(raw,old):
    results={}
    for pair in METHODS:
        tag="_".join(pair)
        data=raw[tag]
        details=previous.result(data)
        results[tag]=dict(bridge=bridge(details,old),**details)
    return results


@torch.no_grad()
def run(h,a,i,step):
    assert sys.flags.isolated and not sys.flags.optimize and step in ("exam","repeat")
    study.old.old.configure()
    cfg=config(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    setup=keep(p/"settings.json",cfg)
    prior=read(previous.folder(h,a,i)/"result.json")
    actors,_,_=previous.study.construct(h,a,i,"select")
    roots=source.start(source.old.folder(h,a,i))
    assert previous.assess(actors["select","own"].desk,roots)==prior["items"]
    raw={}
    for arm,decision in METHODS:
        seen=connect(h,a,i,"select",actors,arm,decision)
        actor=seen["select","own"]
        raw[arm+"_"+decision]=previous.assess(actor.desk,roots)
    scores=evaluate(raw,prior)
    obj=dict(config=setup,items=raw,results=scores)
    if step=="repeat":
        assert read(p/"result.json")==obj
    final=keep(p/"result.json",obj)
    if step=="repeat":
        keep(p/"restart.json",dict(result=final,total=512*len(METHODS)))
    print(a,i,step,scores["matched_joint"]["bridge"],scores["matched_joint"]["contrast"])


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
