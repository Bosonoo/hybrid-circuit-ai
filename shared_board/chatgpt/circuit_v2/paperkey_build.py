"""PAPERKEY. Fit one scalar permission from practice utterances and couple numeric contacts."""
from pathlib import Path
import sys
from functools import lru_cache
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import glanceback_build as base
import timecopy_run as source
import paperkey_cell as cell
import pagecall_run as probe
from inset_cell import ascii_light
from timecopy_run import task,read,keep,digest,signature,files
from pagecall_cases import prior as course

SALT=55719537
RIDGE=1.
ARMS=("select","direct","without")
DIAG=(*ARMS,"sham")
CONTROL=("last","plain","quiet")
CODE=(*source.CODE,*probe.CODE,"paperkey_cell","paperkey_build")


def folder(h,a,i,arm):
    return h/("v2paperkey"+arm+a+str(i))


@lru_cache(None)
def practice():
    examples={}
    def add(text,label):
        if len(text)<=72:
            assert examples.setdefault(text,label)==label
    for text,_ in task.c.practice():
        add(text,int(text in base.course.WHO+base.course.CURRENT))
    rng=np.random.default_rng(SALT)
    for group in (course.orig.TRAIN,course.bank(False,True)):
        for j,forms in enumerate(group):
            for k in rng.permutation(len(forms))[:96]:
                add(forms[k],int(j<4))
    edits=course.bank(False,False)
    for index in rng.permutation(len(edits))[:72]:
        name=course.NAMES[int(rng.integers(480))]
        for form in edits[index]:
            add(form.format(name),0)
    return sorted(examples.items())


def check():
    training=dict(practice())
    exam=set(t for s in task.SITES for q in range(7) for t in task.message(s,q).values() if isinstance(t,str))
    exam.update(task.c.LATER.values())
    assert not exam.intersection(training)
    assert not set(map(course.words,exam)).intersection(map(course.words,training))
    assert not set(w.lower() for w in task.NAMES).intersection(set(word for x in training for word in course.words(x)))
    assert task.lock(training)==source.LOCK and probe.task.check()==probe.LOCK
    assert len(practice())>300 and len(set(training.values()))==2
    return signature([source.LOCK,probe.LOCK,practice(),SALT,RIDGE,CONTROL,DIAG])


def fit(port):
    rows=practice()
    x=torch.stack([cell.words(port.encode(ascii_light(s))) for s,_ in rows])
    labels=torch.tensor([2.*k-1 for s,k in rows],dtype=torch.float64)
    rng=torch.Generator().manual_seed(SALT)
    y=torch.stack((labels,labels[torch.randperm(len(x),generator=rng)]),1)
    w=x.T @ torch.linalg.solve(x @ x.T+RIDGE*torch.eye(len(x),dtype=x.dtype),y)
    assert w.shape==(4097,2) and torch.isfinite(w).all()
    return w.T.contiguous(),dict(within=((x @ w>0)==(y>0)).sum(0).tolist(),
         pieces=int(x[:,:-1].sum()),examples=len(rows),yes=int((labels>0).sum()))


def kind(a):
    assert a in task.c.ACTORS
    return "grurich" if a=="bareequalres" else "rich"


def parts(h,a,i,load=read):
    actor=kind(a)
    source_dir=probe.folder(h,i,actor)
    fit=load(source_dir/"contact.json")
    assert fit["setup"]==digest(source_dir/"settings.json")
    assert load(source_dir/"restart.json")==probe.receipt(source_dir,load(source_dir/"result.json"))
    data=load(source_dir/"settings.json")
    assert data["lock"]==probe.LOCK
    return source_dir,fit,data


def construct(h,a,i):
    cfg,parents,tiles=base.construct(h,a,i)
    assert cfg==read(base.folder(h,a,i)/"settings.json")
    source_dir,learned,data=parts(h,a,i)
    contacts={k:torch.tensor(v,dtype=torch.float64) for k,v in learned["weights"].items() if k=="joint"}
    slow=probe.restore(h,i,kind(a))
    weights,summary=fit(parents["own"].port)
    models={}
    for arm in DIAG:
        for device in ("own","deny"):
            m=cell.Desk(parents[device].desk,slow,contacts,weights[int(arm=="sham")],arm!="direct",arm=="without")
            assert m.net.writer is parents[device].net.writer
            models[arm,device]=base.Hand(m)
    info=dict(**summary,hashes=[base.digest_array(x.numpy()) for x in weights],
              prior=data["model"],coefficients=weights.shape[1],lookup=contacts["joint"].numel(),
              contacts=sum(p.numel() for p in slow.parameters()),extra_state=sum(v.numel() for v in cell.pulse(slow)))
    return models,tiles,info
