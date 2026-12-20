"""Revised desktop lessons only. Reuse the same training objective and world."""
from pathlib import Path
from argparse import ArgumentParser
import sys,json,time,copy
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookplate_train as original
from bookplate_train import (N,B,COUNT,DECAY,RATE,STEPS,THRESHOLD,SCOPE,P,C,POWER,
     FAMILIES,KINDS,digest,signature,store,count,assembly,raw_weights,weights,assign,fit)
from bookplater_cases import practice,lock
from bookplate_align import align,check,TRAIN

LOCK="2559c1d3fca890cf31357589f55e3fe5e9bb9f589e683c4e60d7456da4f5cd53"


def source():
    earlier=original.source()
    assert earlier["bookplate_train"]==TRAIN
    return dict(earlier,**{k:digest(Path(__file__).with_name(k+".py"))
        for k in ("bookplate_align","bookplater_train","bookplater_cases")})


def config(family,seed,proof,model):
    assert lock()==LOCK
    cfg=original.config(family,seed,proof,model)
    return dict(cfg,course=signature(practice(seed)),seal=LOCK,code=source())


def gather(actor,bank,seed):
    # Change neither the document course nor its binding targets.
    ordinary,files=practice(seed)
    assert files==original.practice(seed)[1]
    check(seed,actor.net.reader,actor.port)
    initial=original.answer
    try:
        original.answer=align
        return original.gather(actor,bank,(ordinary,files))
    finally:
        original.answer=initial


def train(root,family,seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    actor,bank,proof=assembly(root,family,seed,"live")
    eye=actor.net.reader
    cfg=config(family,seed,proof,eye)
    folder=root/("v2bookplaterfit"+family+str(seed))
    folder.mkdir(exist_ok=True)
    settings=folder/"settings.json"
    if settings.is_file():
        assert json.loads(settings.read_bytes())==cfg
    else:
        store(settings,cfg)
    t=time.monotonic()
    data,labels,signal=gather(actor,bank,seed)
    before=time.monotonic()-t
    prev=root/("v2bookplatefit"+family+str(seed))
    reference=json.loads((prev/"live.json").read_bytes())["signal"]
    assert signal["labels"]==reference["labels"] and signal["page"]==reference["page"]
    prev_cfg=json.loads((prev/"settings.json").read_bytes())
    assert all(v==prev_cfg[k] for k,v in cfg.items() if k not in ("course","seal","code"))
    print(family,seed,"page",signal["page"],"seconds",round(before,2),flush=True)
    for kind in KINDS:
        file=folder/(kind+".f32")
        path=folder/(kind+".json")
        if path.is_file():
            doc=json.loads(path.read_bytes())
            assert doc["signal"]==signal and doc["hash"]==digest(file) and doc["settings"]==signature(cfg)
            continue
        model=copy.deepcopy(eye)
        start=time.monotonic()
        assert raw_weights(model)==cfg["init"]
        scores=fit(model,data[kind],labels)
        result=raw_weights(model)
        assert result!=cfg["init"] and raw_weights(actor.net.net)==proof["language"]["sha256"]
        if not file.is_file():
            weights(file,model)
        assert digest(file)==result
        record=dict(kind=kind,settings=signature(cfg),signal=signal,hash=result,locked=True,
                    exact=[101,110],seconds=time.monotonic()-start,sense=before,updates=scores)
        store(path,record)
        print(family,seed,kind,round(record["seconds"],2),result,flush=True)


def restore(root,family,seed,kind,clear=False):
    actor,bank,proof=assembly(root,family,seed,kind,clear)
    folder=root/("v2bookplaterfit"+family+str(seed))
    cfg=json.loads((folder/"settings.json").read_bytes())
    model=actor.net.reader
    assert config(family,seed,proof,model)==cfg
    doc=json.loads((folder/(kind+".json")).read_bytes())
    assert doc["settings"]==signature(cfg) and doc["kind"]==kind and doc["locked"]
    file=folder/(kind+".f32")
    assign(file,model)
    assert doc["hash"]==digest(file)==raw_weights(model)
    actor.net.eval().requires_grad_(False)
    return actor,bank,dict(language=proof,kind=kind,hash=doc["hash"],origin=signature(cfg))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",choices=(1,2,3),type=int)
    args=cli.parse_args()
    train(args.root,args.family,args.seed)
