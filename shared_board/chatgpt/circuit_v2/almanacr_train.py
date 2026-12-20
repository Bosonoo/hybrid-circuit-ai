"""Re-use the ALMANAC trainer exactly. Change only the distribution of practice examples."""
from pathlib import Path
import argparse
import time
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from almanac_train import (setup,START,prior,FAMILIES,load,store,train,assign,raw_weights,
           alphabet,labels,observe,electrodes,digest,signature,config as previous,ARMS,N,new,order,array)
from almanacr_cases import sign,audit,course,TASKS

LOCK="55f25c8168d453b776b03fc1b5c8b2d69d645a7637267d2390f64d6da294f769"


def config(family,seed,actor,origin):
    initial=previous(family,seed,actor,origin)
    code={n:digest(Path(__file__).with_name(n+".py")) for n in ("almanacr_cases","almanacr_train")}
    return dict(initial,code=dict(initial["code"],**code),parent_lock=initial["lock"],lock=LOCK)


def verified(root,family,seed):
    setup("cpu",START+seed)
    assert sign(audit())==LOCK
    actor,atlas,origin=prior(root,family,seed,"live")
    cfg=config(family,seed,actor,origin)
    return actor,atlas,cfg,root/("v2almanacrfit"+family+str(seed))


def verify_parent(actor,cfg):
    assert raw_weights(actor.net.net)==cfg["parent"]["language"]["language"]["sha256"]
    assert raw_weights(actor.net.reader)==cfg["parent"]["hash"]


def fit(root,family,seed):
    actor,atlas,cfg,path=verified(root,family,seed)
    path.mkdir(exist_ok=True)
    ref=load(root/("v2almanacfit"+family+str(seed))/"settings.json")
    assert all(v==cfg[k] for k,v in ref.items() if k not in ("lock","code"))
    assert cfg["parent_lock"]==ref["lock"]
    if not (path/"settings.json").exists():
        store(path/"settings.json",cfg)
    assert load(path/"settings.json")==cfg
    batch=None
    for arm in ARMS:
        saved=path/(arm+".json")
        if saved.exists():
            doc=load(saved)
            assert doc["settings"]==signature(cfg) and doc["sha"]==digest(path/(arm+".f32"))
            continue
        if batch is None:
            start=time.monotonic()
            rows=list(course(seed))
            batch,meta=observe(actor,atlas,rows)
            assert meta.pop("optical")==N*(1+len(TASKS))
            del meta["reads"]
            meta.update(seconds=time.monotonic()-start)
            y=labels(alphabet(actor),rows)
            print(family,seed,round(meta["seconds"],1),meta["tokens"],flush=True)
        doc=train(path,seed,arm,meta,cfg,batch,electrodes(actor),y)
        verify_parent(actor,cfg)
        store(saved,doc)
        print(arm,doc["initial"],doc["final"],round(doc["seconds"],2),flush=True)


def restore(root,family,seed):
    actor,atlas,cfg,path=verified(root,family,seed)
    assert load(path/"settings.json")==cfg
    nets={}
    for arm in ARMS:
        history=load(path/(arm+".json"))
        assert history["settings"]==signature(cfg) and history["arm"]==arm
        assert history["restart"]==list(range(101,111))
        net=new(seed)
        assign(path/(arm+".f32"),net)
        assert raw_weights(net)==history["sha"]==digest(path/(arm+".f32"))
        nets[arm]=net.eval().requires_grad_(False)
    return actor,atlas,nets,cfg


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    fit(**vars(cli.parse_args()))
