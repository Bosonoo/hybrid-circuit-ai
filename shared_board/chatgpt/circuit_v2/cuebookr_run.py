"""CUEBOOKR. Local CPU entry, private frozen author and same four-way exam."""
from pathlib import Path
import os
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cuebook_run as u
import cuebookr_fit as training
import cuebookr_read as observe
import cuebook_gate as gate
import local_headroom as room
from cuebook_run import w,d,b

FAMILIES=(*b.ACTORS,"onceballadlarge")


def folders(h,a,i):
    prev=h/("v2cuebook"+a+str(i))
    if a=="onceballadlarge":
        prev=prev/"cuebook"
    return prev,h/("v2cuebookr"+a+str(i))


def load(h,a,i):
    assert a in FAMILIES and i in (1,2,3)
    pre,p=folders(h,a,i)
    if a=="onceballadlarge":
        storage=h/("v2seafoldcourse"+str(i))
        info=w.prepare(storage,"cpu")
        net=w.build(storage,info,"cpu").requires_grad_(False).eval()
        q=pre.parent/"course_aligned"
        fit=w.read(q/"fit.json")
        assert fit["method"]["parent"]==w.flat(net)
        assert fit["method"]["input"]==w.digest(storage/"manifest.json")
        assert fit["witness"]==w.read(q/"pre.json")["witness"]
        w.load_flat(q/"editable.f32",w.select(net),w.CHANGE,fit["trained"])
        assert w.flat(net,w.select(net))==fit["method"]["immutable"]
        x,y=w.stream(storage,"aligned","cpu")
        raw=d.build(h,i,(x.numpy(),y.numpy()))
        recipe=w.read(pre/"settings.json")["source"]
        assert recipe["author"]==w.digest(q/"fit.json") and recipe["actor"]==a
        assert recipe["methods"]==w.read(h/("v2cuebooksource"+str(i))/"receipt.json")["cue"]
    else:
        net,cfg,fit=b.load(h,a,i)
        pair,target,_,meta=d.lesson.generate(h,i)
        assert cfg["targets"]==meta
        raw=d.build(h,i,(pair[0],target))
        x=torch.from_numpy(pair[0]).long()
        y=torch.from_numpy(target).long()
        recipe=dict(actor=a,author=w.digest(b.folder(h,a,i)/"fit.json"),code=u.source(),stream=u.PLAN[i-1])
    assert w.stamp(u.m.direct(raw))==u.PLAN[i-1]
    memory,history=gate.load(pre,raw,net,recipe)
    gate.select(pre,memory,history,"learned")
    return net,memory,raw,x,y


def run(h,a,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize
    assert h.resolve()==h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert phase in ("smoke","train","exam","replay")
    assert a in FAMILIES and i in (1,2,3)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    wait=lambda:room.wait_disk(h)
    wait()
    pre,p=folders(h,a,i)
    net,memory,raw,x,y=load(h,a,i)
    origin=observe.provenance(pre)
    if phase in ("smoke","train"):
        if phase=="train":
            assert not p.exists()
            assert w.read(pre/"exam.json")["proof"]==w.read(pre/"replay.json")["proof"]
        training.train(p,i,net,memory,raw,x,y,origin,phase=="smoke",wait)
    else:
        assert a in b.ACTORS,"large CPU timing differs from the original GPU path"
        observe.read(p,net,memory,raw,b.pack.prompts(h,i),i,origin,phase,"cpu",pre,wait)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
