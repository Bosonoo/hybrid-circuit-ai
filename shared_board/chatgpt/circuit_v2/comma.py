"""Frozen paired punctuation test on ALMANAC's own pixel reader and timeline."""
import argparse
from pathlib import Path
import sys
import time
import torch
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
import comma_cases as design
from codicil import save,score,COLS
from almanac_sense import observe,electrodes,labels,alphabet,array
from almanac_train import restore,verify_parent,FAMILIES,load,digest
from almanac_run import settings

SEAL="19a9ae3ffe1d07f52fad1c8cc7abbc9a26d53887477bfbbe8c2cd8307ec1f13f"


def folder(h,a,i):
    return h/("v2comma"+a+str(i))


def proof(h,a,i):
    path=h/"v2books/edition1/alphabet.json"
    deck=design.panel(Tokenizer.from_file(str(path)))
    assert deck["seal"]==SEAL
    orig=h/("v2almanac"+a+str(i))
    old=load(orig/"question.json")
    assert deck["questions"]==old["sense"]["checksum"][1] and old["sense"]["optical"]==336
    return dict(alphabet=digest(path),family=a,seed=i,course=SEAL,specs=list(COLS),
        pieces=deck["pieces"],question_tensor=deck["questions"],training=design.curriculum(i),
        original=digest(orig/"question.json"),baseline=digest(orig/"settings.json"),
        code={x:digest(Path(__file__).with_name(x+".py")) for x in ("comma","comma_cases","codicil")})


def one_tick(net,x,valid,h,contacts,forbid=(),shift=0):
    """In blocked examiner runs, hold only specified Timeline charges on one contact."""
    v=net.inlet(x).tanh()
    gates=net.rate(v).sigmoid()*valid.unsqueeze(2)
    n=torch.arange(len(x))
    times=contacts+shift
    assert valid[n,times].all()
    active=gates[n,times].clone()
    for g in forbid:
        gates[n,times,g]=0.
    state=h
    for u,q in zip(v.unbind(1),gates.unbind(1),strict=True):
        source=torch.cat([u[:,None],state[:,:3],u[:,None].expand(-1,2,-1)],1)
        state=state+q.unsqueeze(2)*(source-state)
    return state,active


def run_panel(net,rail,mode,batch,targets,mark,contacts,old):
    x,valid,q,m=batch
    origin=net.receive(x,valid)
    assert array(origin)==old["origin"]
    seed=origin.repeat_interleave(len(design.SPECS),0)
    check=array(seed)
    normal=net.receive(q,m,seed)
    result={}
    variants={"normal":([],0)}
    if mark=="comma":
        variants.update(design.BLOCKS)
    for name,(groups,t) in variants.items():
        # Interventions never consult an expected output, event sequence or permission.
        if mark=="comma":
            state,gates=one_tick(net,q,m,seed,contacts,groups,t)
            if name=="normal":
                assert torch.equal(normal,state)
        else:
            state,gates=normal,None
        result[name]=dict(hash=array(state),gate=None if gates is None else gates.tolist())
        for key in ("answer","bypass"):
            o=net.resolve(state,rail,mode,key=="bypass")
            values=score(o,targets)
            result[name][key]=values.tolist()
            if mark=="comma" and name=="normal":
                required=torch.tensor(old[key])[:,4]
                assert torch.equal(values[::6][:,[0,1,-4,-3,-2,-1]].long(),required)
            if groups:
                # Control cells never take input from a content-only intervention here.
                assert torch.equal(values[:,:2],torch.tensor(result["normal"][key])[:,:2])
    assert check==array(seed)
    return result


@torch.no_grad()
def run(h,a,i):
    cfg=proof(h,a,i)
    source=h/("v2almanac"+a+str(i))
    ref=load(source/"question.json")
    actor,atlas,nets,parent=restore(h,a,i)
    assert load(source/"settings.json")==settings(parent,nets)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    setting=p/"settings.json"
    if not setting.exists():
        save(setting,cfg)
    assert load(setting)==cfg
    for mark in design.MARKS:
        out=p/(mark+".json")
        if not out.exists():
            t=time.monotonic()
            data=design.scenes(mark)
            signals,meta=observe(actor,atlas,data,False)
            for key in ("history","start","rail"):
                assert meta[key]==ref["sense"][key]
            assert meta["optical"]==7*len(data)
            reader=design.panel(Tokenizer.from_file(str(h/"v2books/edition1/alphabet.json")))
            q=[[1,*v,3,2] for v in reader["ids"][mark]]*len(data)
            padded=torch.nn.utils.rnn.pad_sequence([torch.tensor(v) for v in q],batch_first=True,padding_value=4)
            assert array(padded)==meta["checksum"][1] and torch.equal(signals[3],padded>=8)
            branch=torch.tensor(cfg["pieces"]*len(data),dtype=torch.long)
            target=labels(alphabet(actor),data)
            res={arm:run_panel(net,electrodes(actor),arm,signals,target,mark,branch,
                              ref["receipts"][arm]) for arm,net in nets.items()}
            verify_parent(actor,parent)
            assert load(source/"settings.json")==settings(parent,nets)
            save(out,dict(sense=meta,settings=digest(setting),results=res,seconds=time.monotonic()-t))
        doc=load(out)
        assert doc["settings"]==digest(setting)
        print(a,i,mark,round(doc["seconds"],1),*[int(sum(r[2] for r in z["normal"]["answer"][::6]))
              for z in doc["results"].values()],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=FAMILIES)
    cli.add_argument("i",type=int,choices=(1,2,3))
    run(**vars(cli.parse_args()))
