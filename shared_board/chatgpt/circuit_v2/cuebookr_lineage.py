"""Verify each returned read path, preserving differences from earlier fits."""
from pathlib import Path
from hashlib import sha256
import numpy as np
from cuebookr_read import provenance,w

BIG="onceballadlarge"


def lineage(a,i,previous,trial,settings,read=w.read):
    local=trial/"cuebook"if a==BIG else previous
    seed=read(local/"settings.json")
    old=read(previous/"settings.json")
    practice=read(local/"training.json")
    earlier=read(previous/"training.json")
    report=provenance(local)
    original=provenance(previous)
    assert seed["seed"]==i and old["seed"]==i==settings["seed"]
    assert seed["data"]==old["data"] and seed["writer"]==old["writer"]==settings["author"]
    assert practice["settings"]==w.digest(local/"settings.json")
    assert earlier["settings"]==w.digest(previous/"settings.json")
    assert seed["source"]["actor"]==a==old["source"]["actor"]
    assert report==settings["prior"] and report["modules"]==original["modules"]
    if a==BIG:
        for p,x in ((previous,old),(local,seed)):
            q=p.parent/"course_aligned"
            fit=read(q/"fit.json")
            assert w.digest(q/"fit.json")==x["source"]["author"]
            assert fit["trained"]==w.digest(q/"editable.f32")
            assert fit["witness"]==read(q/"pre.json")["witness"]
            assert fit["saved"]==360 and fit["updates"][:10]==read(q/"pre.json")["updates"][-10:]
        assert all(old["source"][k]==seed["source"][k]for k in ("actor","stream","methods"))
    for p,cfg,fit in ((previous,old,earlier),(local,seed,practice)):
        assert cfg["memory"]==fit["evidence"]["reader"]==w.digest(p/"reader.f32")
        assert fit["mixture"]==w.digest(p/"mixture.f32")
        for key in ("learned","scrambled"):assert fit["records"][key]["values"]==w.digest(p/(key+".f32"))
    def fingerprint(p):return sha256((p/"reader.f32").read_bytes()+(p/"learned.f32").read_bytes()).hexdigest()
    assert settings["reader"]==fingerprint(local)
    variants=("reader","mixture","learned","scrambled")
    if a==BIG:variants+=("author",)
    rows=[]
    for state in variants:
        def path(p):return p.parent/"course_aligned"/"editable.f32" if state=="author" else p/(state+".f32")
        left,right=path(previous),path(local)
        x,y=[np.memmap(p,mode="r",dtype="<f4")for p in (left,right)]
        assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
        n=int((x!=y).sum())
        if state=="author":assert n==0 and w.digest(left)==w.digest(right)
        rows.append(dict(tensor=state,earlier=w.digest(left),returned=w.digest(right),count=len(x),
                         changed=n,maximum=float(abs(x-y).max()),norm=float(np.linalg.norm(x-y))))
    same=all(r["earlier"]==r["returned"] for r in rows if r["tensor"]!="scrambled")
    if a!=BIG:assert same
    return rows,same


def actual(h,a,i,source):
    previous,root=source.folders(h,a,i)
    net,earlier,raw,_,_=source.load(h,a,i)
    config=w.read(root/"settings.json")
    rows,same=lineage(a,i,previous,root,config)
    if a==BIG:
        p=root/"cuebook"
        gate=source.gate
        reader,log=gate.load(p,raw,net,w.read(p/"settings.json")["source"])
        gate.select(p,reader,log,"learned")
    else:reader=earlier
    assert w.flat(reader)==config["reader"] and w.flat(net)==config["author"]
    return net,reader,raw,earlier,same


def comparisons(early,recent):
    assert set(early)==set(recent)
    for name,old in sorted(early.items()):
        if name=="account":
            assert old==recent[name]
            continue
        new=recent[name]
        assert len(old["ids"])==len(new["ids"])==12
        short=lambda ids:[t for t in ids if t>=0]
        same=sum(short(a)==short(b)for a,b in zip(old["ids"],new["ids"],strict=True))
        yield dict(task=name,unchanged=same,total=12,old_ids=w.stamp(old["ids"]),new_ids=w.stamp(new["ids"]))
