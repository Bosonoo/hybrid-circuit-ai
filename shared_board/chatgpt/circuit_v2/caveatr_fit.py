"""CAVEATR. Use the original initialisation, training transitions and restart test."""
import argparse
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import caveat_fit as base
from caveat_fit import (setup,VERSIONS,digest,read,save,sig,fit,verify,proof,pack,evaluate,
                        SheetAlphabet,init,raw_weights,assign,THRESHOLD,order)
from caveatr_cases import build,ALPHABET

LOCK="86bd7c4793632fc0f7514c7cc8dec93b2a90bd644f10d83ee1306a26be6aef61"
STAGES=("lesson","novel","earlier","fresh","name")
TESTS=("novel","earlier","fresh","name")


def folder(h,i):
    return h/("v2caveatr"+str(i))


def config(h,i):
    p=base.folder(h,i)
    cfg=base.config(h,i)
    assert read(p/"settings.json")==cfg
    assert read(p/"result.json")=={k:sig(verify(p,k,cfg)) for k in VERSIONS}
    assert read(p/"exam.json")=={k:digest(p/k/"exam.json") for k in VERSIONS}
    return dict(cfg,lock=LOCK,parent=sig(cfg),oldexam=digest(p/"exam.json"),
           oldlesson=digest(p/"practice.json"),models=digest(p/"result.json"),
           code=dict(cfg["code"],**{s:digest(Path(__file__).with_name(s+".py"))
                               for s in ("caveatr_cases","caveatr_fit","faintink_cases")}))


def materials(h):
    cases,seal=build()
    assert seal==LOCK and tuple(cases)==STAGES
    file=h/"v2books"/"edition1"/"alphabet.json"
    assert digest(file)==ALPHABET
    port=SheetAlphabet(file)
    return {stage:pack(port,group) for stage,group in cases.items()}


def restore(h,i,kind="ordered"):
    p=folder(h,i)
    cfg=config(h,i)
    assert cfg==read(p/"settings.json")
    r=verify(p,kind,cfg)
    assert read(p/"result.json")[kind]==sig(r)
    result,_=init(kind,i)
    assert raw_weights(result)==r["initial"]
    assign(p/kind/"parameters.f32",result)
    assert raw_weights(result)==r["parameters"]
    return result.eval().requires_grad_(False)


def run(h,i):
    cfg=config(h,i)
    p=folder(h,i)
    q=base.folder(h,i)
    p.mkdir(exist_ok=True)
    save(p/"settings.json",cfg)
    data=materials(h)
    summary={k:dict(name=k,n=len(v),sites=v.shape[2],proof=proof(v)) for k,v in data.items()}
    for k in ("novel","earlier"):
        assert read(q/"practice.json")[k]==summary[k]
    save(p/"practice.json",summary)
    # Fit all three before inspecting the new test cases.
    receipts={}
    for kind in VERSIONS:
        new=fit(p,kind,cfg,data)
        prior=verify(q,kind,base.config(h,i))
        assert new["initial"]==prior["initial"]
        assert new["count"]==prior["count"] and new["updates"]==prior["updates"]
        receipts[kind]=sig(new)
    save(p/"result.json",receipts)
    for kind in VERSIONS:
        then=base.restore(h,i,kind)
        now=restore(h,i,kind)
        old={k:evaluate(then,data[k]) for k in TESTS}
        for k in ("novel","earlier"):
            assert old[k]==read(q/kind/"exam.json")["scores"][k]
        new={k:evaluate(now,data[k]) for k in STAGES}
        save(p/kind/"exam.json",dict(stamp=receipts[kind],original=old,updated=new))
        for stage in ("novel","fresh","name"):
            print(i,kind,stage,[(sum(a>=THRESHOLD for a,b in row[stage]),
                sum(b>=THRESHOLD for a,b in row[stage]),sum(a>=THRESHOLD>b for a,b in row[stage]))
                for row in (old,new)],flush=True)
    save(p/"exam.json",{k:digest(p/k/"exam.json") for k in VERSIONS})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("h",type=Path)
    parser.add_argument("i",type=int,choices=(1,2,3))
    run(**vars(parser.parse_args()))
