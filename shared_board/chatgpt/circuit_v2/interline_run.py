"""Free replies first. Examine the four signed rows only after speaking."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import sys
import time
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import store,digest,signature
from interline_cases import panel,STUDY,lock
from tapestry_train import FAMILIES,restore_model
from tapestry_run import source as original
from weft_run import stamp,prefix,answer,retain_private
from weft_cell import WORDS,P,C,LIMIT


def source():
    return dict(original(),**{n:digest(Path(__file__).with_name(n+".py"))
                              for n in ("interline_cases","interline_run")})


def scan(reader,port,rows):
    trace=sha256()
    core=sha256()
    responses=[]
    probes=[]
    for start in range(0,len(rows),12):
        chunk=rows[start:start+12]
        seq=[prefix(reader.codec,x) for x in chunk]
        _,state=reader.advance(seq)
        before=stamp(state)
        trace.update(before.encode())
        core.update(stamp(state[:-1]).encode())
        # The answer is fixed before any row or task diagnostic.
        result,_=answer(reader,port,state)
        responses.extend(result)
        assert before==stamp(state)
        hot,bank,read,who,age=state[-1]
        assert not hot.any() and not who.any() and not age.any()
        mag=bank.reshape(-1,WORDS,P,C)
        assert torch.isfinite(mag).all() and float(mag.abs().max())<=1.00001
        scores=F.linear(mag,reader.net.code)/C
        best,ids=scores.max(-1)
        for words,prob,maxima in zip(ids.tolist(),read.tolist(),best.tolist(),strict=True):
            probes.append(dict(rows=words,prob=prob,peaks=maxima))
    return dict(answers=responses,diagnostic=probes),dict(before=trace.hexdigest(),
            body=core.hexdigest(),n=len(rows))


def reference(root,tag,k,values,trace):
    d=root/("v2tapestryshown"+tag)
    record=json.loads((d/(k+".json")).read_bytes())
    assert record["settings"]==signature(json.loads((d/"settings.json").read_bytes()))
    assert digest(d/(k+".private"))==record["private"]
    info=record["detail"]
    assert trace["before"]==info["before"] and trace["body"]==info["underlying"]
    raw=json.loads((d/(k+".private")).read_bytes())
    assert values["answers"]==raw["live"]
    return record["private"]


@torch.inference_mode()
def run(root,family,seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    reader,port,proof=restore_model(root,family,seed,"shown")
    tag=family+str(seed)
    folder=root/("v2interline"+tag)
    folder.mkdir(exist_ok=True)
    cfg=dict(family=family,seed=seed,origin=proof,kind="shown",length=P,drive=LIMIT,tests=lock(),
             sites=list(STUDY),code=source(),cpu=True)
    p=folder/"settings.json"
    if p.exists():
        assert json.loads(p.read_bytes())==cfg
    else:
        store(p,cfg)
    for site in ("main","novel",*STUDY[1:-1]):
        if (folder/(site+".json")).exists():
            continue
        start=time.monotonic()
        values,trace=scan(reader,port,list(panel(site)))
        trace["earlier"]=reference(root,tag,site,values,trace) if site in ("main","novel") else ""
        dt=time.monotonic()-start
        retain_private(folder,site,cfg,values,dt,trace)
        print(tag,site,trace["n"],round(dt,1),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    args=cli.parse_args()
    run(args.root,args.family,args.seed)
