"""INVITER. Reuse the INVITE body, optimizer and initialisation with a new balanced deck."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import invite_fit as base
from invite_fit import (new,verify,main,digest,read,sig,count,raw_weights,proof,assign,save,
                        TOTAL,order,study)
from inviter_cell import attach
from inviter_cases import ARMS,VERSIONS,freeze
from inviter_tape import build

LOCK="7b4e7dca856610abbe77af3d8ea0a1e93deda2765ebdebd846f424f621768e7c"


def folder(root,a,i):
    return root/("v2inviter"+a+str(i))


def prepare(root,a,i):
    old=base.folder(root,a,i)
    assert (old/"result.json").is_file()
    prior,model,atlas,x,_,cfg=base.prepare(root,a,i)
    assert old==prior and base.LOCK==cfg["seal"]
    # The old checksum locks the settings and both earlier fit receipts.
    for k in VERSIONS:
        assert read(old/"result.json")[k]==sig(verify(old/k,k,cfg))
    train,tests,lock=freeze()
    assert lock==LOCK and x==train
    codes=dict(cfg["code"])
    for k in ("inviter_cell","inviter_tape","inviter_cases","inviter_fit","hesitate_cell",
              "hesitater_cases","notepad_cases"):
        codes[k]=digest(Path(__file__).with_name(k+".py"))
    work=dict(cfg,seal=lock,code=codes,narrow=digest(old/"result.json"),
              narrow_settings=digest(old/"settings.json"),start=base.LOCK,conditions=list(ARMS))
    out=folder(root,a,i)
    out.mkdir(exist_ok=True)
    save(out/"settings.json",work)
    return out,model,atlas,train,tests,work


def train(root,a,i):
    out,prior,atlas,train,_,cfg=prepare(root,a,i)
    records={}
    session=None
    for variant in VERSIONS:
        if not (out/variant/"result.json").is_file() and session is None:
            features,labels,receipt=build(prior,atlas,train)
            previous=read(base.folder(root,a,i)/"practice.json")
            assert all(receipt[k]==previous[k] for k in ("goals","accounts","examples","allow",
                                                        "hold","keep","swapped"))
            assert receipt["inputs"]!=previous["inputs"]
            save(out/"practice.json",dict(**receipt,order=cfg["order"]))
            session=features,labels
        records[variant]=sig(study(out,variant,cfg,session))
    save(out/"result.json",records)


def layer(out,cfg,version):
    r=verify(out/version,version,cfg)
    assert sig(r)==read(out/"result.json")[version]
    net=new(cfg["seed"])
    assign(out/version/"parameters.f32",net)
    assert raw_weights(net)==r["trained"]
    return net


def actors(out,prior,cfg):
    old=base.folder(out.parent,cfg["arm"],cfg["seed"])
    assert digest(old/"result.json")==cfg["narrow"] and digest(old/"settings.json")==cfg["narrow_settings"]
    lower=layer(old,read(old/"settings.json"),"active")
    broad=layer(out,cfg,"active")
    control=layer(out,cfg,"reassigned")
    return dict(parent=prior,narrow=attach(prior,lower,False),source=attach(prior,lower,True),
                varied=attach(prior,broad,False),both=attach(prior,broad,True),
                shuffled=attach(prior,control,True))


if __name__=="__main__":
    main(train)
