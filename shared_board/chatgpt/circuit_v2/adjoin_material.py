"""ADJOIN. Pair the identical training examples with two versions of the native word currents."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import adjoin_cases as cases
import coxswain_fit as history
import placecard_fit as old
from placecard_fit import (torch,F,vote,grouped,checkpoint,snapshot,save,read,sha,setup,identity,
                           fingerprint,pin,STEPS)
from adjoin_cases import SOURCES,HEADS,TRAIN,ARMS

ROOT="v2adjoin29"
PARAMS=7047
STAMPS=("8addba98bfda56e3c70a450b9a73fe1574909704d0a40f8d4b37fded584facfe",
        "c06e005526504b790a3a53edaafe874e628dc2214de503f8f6f5f55889ec5dda",
        "40b76cc213773d7f73b4566b90073383345e760813863e2bae848e42a827311b")


def folder(h,i,a=""):
    assert h.is_dir() and h.resolve()==h and i in (1,2,3)and a in ("",*TRAIN)
    d=h/ROOT/str(i)/a
    assert d.resolve()==d and not any((v/".git").exists()for v in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(d,t,limit=3600,extra=0):
    assert time.monotonic()-t+extra<limit and shutil.disk_usage(d).free>17*2**30+8*2**20
    root=d.parent if d.name in TRAIN else d
    assert sum(p.stat().st_size for p in root.rglob("*")if p.is_file())<248*2**20


def code():
    return dict(study=sha(Path(__file__)),cases=sha(Path(cases.__file__)),
                parent=pin(old.code()),commands=pin(history.code()))


def prepare(h,i):
    assert cases.audit(i)==STAMPS[i-1]
    actor,meta=old.origin(h,i)
    nodes={}
    proofs={}
    state=actor.author.net.threader.state_dict()
    for a in SOURCES:
        layer,p=old.trained(h,i,a,meta,state)
        nodes[a]=layer
        proofs[a]=dict(record=pin(p),net=fingerprint(layer.state_dict()))
    assert len({q["net"]for q in proofs.values()})==2
    head,prior=history.load(h,i,"direct")
    mark=fingerprint(head.state_dict())
    assert mark==fingerprint(actor.author.command.state_dict())==prior["rows"][-1]["writer"]
    assert sum(p.numel()for p in head.parameters())==PARAMS and history.PARAMS==PARAMS
    schedule=history.stream(i)
    assert len(schedule)==STEPS==1024 and pin(schedule)==prior["cfg"]["order"]
    cfg=dict(seed=i,package=meta["package"],actor=meta["actor"],record=pin(meta),readers=proofs,
              command=mark,original=pin(prior),scripts=grouped(code),design=STAMPS[i-1],
              steps=STEPS,route=pin(schedule),paired=pin(cases.previous.schedule(i)),engine=str(torch.__version__))
    return actor,nodes,cfg


def bind(layer,base):
    x,_,v=base
    assert x.shape==(*v.shape,136) and len(v)in (16,32)
    token=x[:,:,:39].contiguous()
    pair,sites=vote.views(layer.layer,token,v)
    assert pair[0].shape==(*v.shape,96)
    result=torch.cat((x[:,:,:40],pair[0]),-1)
    return result,None,v


def isolated(layer,x,v):
    return bind(layer,(torch.cat((x,x.new_zeros(*v.shape,97)),2),None,v))


@torch.no_grad()
def new_questions(actor,i,nodes):
    before=identity(actor)
    course=cases.previous.lessons(i)
    result=[]
    for group in course:
        lines=[v[0]for v in group]
        x,_,valid=actor.author.surface.lines(lines)
        target=torch.tensor([int(z[1]==1)for z in group])
        assert target.tolist()==[0,1]*8
        assert valid.sum(1).tolist()==[len(cases.words(s))for s in lines]
        result.append((x.clone(),valid.clone(),target))
    assert identity(actor)==before
    # Verify the ordinary zero-recognition view through the actual FAIRLEAD call.
    for n in (0,127,255):
        x,v,_=result[n]
        seen=actor.author.surface.lines([z[0]for z in course[n]])
        assert torch.equal(v,seen[2])and torch.equal(x,seen[0])
        for layer in nodes.values():
            ordinary=history.cell.observe(layer,seen,x.new_zeros(len(v),64,256))
            expected=isolated(layer,x,v)
            assert torch.equal(ordinary[2],expected[2])and torch.equal(ordinary[0],expected[0])
    return result


@torch.no_grad()
def memories(h,i,clock):
    floor=history.Floor(h,h/"v2inlet27",i)
    materials,source=history.packets(h,i,floor,clock)
    old_record=history.load(h,i,"direct")[1]
    assert len(materials)==128 and source["material"]==old_record["cfg"]["material"]
    return [s[:3]for s in materials],source


@torch.no_grad()
def batch(layer,routes,extra,earlier):
    packets=[]
    common=[]
    gap=0.
    for group in routes:
        layers=[]
        for old_view,label,mark,site in group:
            new=bind(layer,old_view)
            gap=max(gap,float((new[0]-old_view[0]).abs().max()))
            assert torch.equal(new[0][:,:,:40],old_view[0][:,:,:40])
            if earlier:assert torch.equal(new[0],old_view[0])
            layers.append((new,label,mark,site))
            common.append((new[0][:,:,:40],new[2],label,mark,site))
        packets.append(layers)
    pairs=[]
    for x,v,y in extra:
        view=isolated(layer,x,v)
        assert not view[0][:,:,39].count_nonzero()
        pairs.append((view,y))
        common.append((view[0][:,:,:40],v,y))
    assert (gap==0)==earlier and len(packets)==128 and len(pairs)==256
    return (packets,pairs),dict(shared=fingerprint(common),features=fingerprint((packets,pairs)),
                             delta=round(gap*1.e6))
