"""Compatible loading and independent CPU retention tests for both SCRIPTORIUM conditions."""
from pathlib import Path
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scriptorium_fit as training
import scriptorium_cases as worlds
import autograph_play as original
from scriptorium_fit import (read,old,data,source,method,verify,wrap,setup,checksum,signature as conf,
                             folder as fitted,code,torch,STEPS,store,digest,COURSES,PARENTS)
from autograph_play import (paper,play,sample,private,fingerprint,DRAWS,RESTART,NOTES,PANELS,N,OLD,finalize)
from scriptorium_cases import signature
PHASES=("openings","retention","restart")


def folder(h,a,i,k):
    return h/("v2scriptoriumread"+k+a+str(i))


def inherited(h,a,i,k):
    s,_=source(h,a,i)
    _,_,c=data(h,i,k)
    cfg=method(h,a,i,k,s,c)
    verified=[]
    for phase in ("pre","fit"):
        p=fitted(h,a,i,k,phase)
        sign=read(p/"approved.json")
        assert read(p/"settings.json")==cfg and conf(cfg)==sign["settings"]
        assert sign["steps"]==digest(p/"steps.jsonl")
        pre=phase=="pre"
        q=read(p/"proof.json")
        record=old.lines(p/"steps.jsonl")
        seal=verify(cfg,record,q,pre)
        assert conf(q)==sign["proof"] and sign["checkpoint"]==seal["sha256"]
        assert seal["flat"]==sign["flat"]
        verified.append(sign)
    assert verified[0]["proof"]==verified[1]["proof"]
    assert verified[0]["flat"]==record[0]["model"]
    setup("cpu",i)
    net=wrap(training.parent.network(a,False),cfg,False)
    bank=training.retrieve(p,cfg,STEPS)
    net.load_state_dict(bank["model"])
    assert checksum(net)==sign["flat"] and training.count(net)==cfg["total"]
    del bank
    net.eval().requires_grad_(False)
    path=h/"v2books/edition1/alphabet.json"
    assert digest(path)==cfg["alphabet"]
    reader=old.Reader(path,net,i)
    port=old.SheetAlphabet(path)
    port.audit(reader)
    return reader,port,dict(count=cfg["total"],origin=cfg["parent"],sha256=sign["flat"],
               checkpoint=sign["checkpoint"],alphabet=cfg["alphabet"],fit=conf(cfg),updates=STEPS)


def settings(h,a,i,k,weights):
    cfg=original.settings(h,a,i,k,weights)
    cfg.update(snapshot=worlds.lock(),signature=conf(code()),library=original.conf(original.code()),
        audit={s:digest(Path(__file__).with_name(s+".py")) for s in
        ("scriptorium_play","scriptorium_cases","autograph_play","autograph_cases")})
    return cfg


@torch.inference_mode()
def run(h,a,i,k,mode):
    r,port,source=inherited(h,a,i,k)
    cfg=settings(h,a,i,k,source)
    p=folder(h,a,i,k)
    if mode=="openings":
        p.mkdir(exist_ok=True)
        if not (p/"settings.json").is_file():
            store(p/"settings.json",cfg)
    assert cfg==read(p/"settings.json")
    if mode=="restart":
        done=read(p/"result.json")
        assert done==finalize(p,cfg)
        checks={}
        for panel,d,example in RESTART:
            base,meta=paper(p,panel,cfg)
            t,m=play(r,port.mask,i,panel,(d,example))
            assert len(t)==len(m)==1
            q=str(d)
            assert t[q]=={k:base[q][k] for k in ("opening",*NOTES,example)}
            assert m[q]=={k:meta["trace"][q][k] for k in t[q]}
            checks[panel]=signature([t,m])
        status=dict(result=digest(p/"result.json"),restored=checks,
                    prompts=len(RESTART)*N,confirmed=len(RESTART)*N*(2+len(NOTES)))
        if not (p/"restart.json").exists():
            store(p/"restart.json",status)
        assert read(p/"restart.json")==status
        print(a,i,k,"replayed",status["confirmed"],flush=True)
        return
    for name in PANELS if mode=="openings" else OLD:
        result=sample(h,a,i,k,p,name,r,port.mask,cfg)
        print(a,i,k,name,*([result[u] for u in
            ("valid","immediate","later","item","edit","both_recall","both_whole","passed")]
            if name in PANELS else [result]),flush=True)
    if mode=="retention":
        done=finalize(p,cfg)
        if not (p/"result.json").exists():
            store(p/"result.json",done)
        assert done==read(p/"result.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h",type=Path)
    parser.add_argument("a",choices=PARENTS)
    parser.add_argument("i",type=int,choices=(1,2,3))
    parser.add_argument("k",choices=COURSES)
    parser.add_argument("mode",choices=PHASES)
    run(**vars(parser.parse_args()))
