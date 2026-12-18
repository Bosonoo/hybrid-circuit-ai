"""One diagnostic panel. Reading a confirmation is part of the task."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

import assembly
import checkpoint as ck
from alias_memory import inspect,archive,address,prefix
from alias_visits import Demonstration,history,prompts
import alias_school as examples
from trainer import now
from visit_full import fp
from word_contact import unpack
from weave import replay


@torch.no_grad()
def check(a):
    net,_=assembly.load(a.checkpoint,"cpu")
    assert net.core.seed==1
    origin=examples.CHECK
    n=8
    dest=ck.private(a.name)
    dest.mkdir(exist_ok=False)
    info=dict(usd=0,os_input=False,origin=origin,checkpoint=a.checkpoint,digest=fp(a.checkpoint))
    ck.record(dest/"settings.json",dict(**info,at=now(),sources=ck.source()))
    h=history(origin,n)
    demo=Demonstration(net,"cpu")
    state=None
    rows=[]
    for day in (1,2):
        lines=prompts(h,n,day,origin)
        state,r=demo.teach(h,n,day,origin,state)
        x=unpack(state.live.retina)[0]
        teach=net.enrol(prefix(x))
        question=h["stage2"]["requests"]
        expect=replay(net,demo.pad,lines)
        direct=replay(net,demo.pad,question)
        signal=net.enrol(prefix(direct))
        present,rgb,_,_=inspect(archive(state.live),address(direct))
        actual=h["original" if day==1 else "corrected"]
        target=torch.from_numpy(examples.ui.colour.SWATCH[actual]).float()/255.
        correct=(rgb-target).norm(dim=1)<.10
        result=dict(day=day,read=sum(r["read"]),unexpected=sum(r["event"]),
            requested=sum(r["changed"][:3*n]),negative=sum(r["changed"][3*n:]),links=r["links"],
            code_agreement=int((address(expect)==address(x)).all(1).sum()),
            recognized=int(present[:3*n].sum()),unknown=int(present[3*n:].sum()),
            direct_valid=int(((signal[:2*n,1:]>.8).all(1)).sum()),
            direct_denied=int((signal[2*n:3*n,2]<=.8).sum()),
            calibrated=int((correct[:3*n]&present[:3*n,0]).sum()))
        print(result,flush=True)
        rows.append(dict(**result,write=teach.tolist(),query=signal.tolist()))
    ck.record(dest/"alias_check.json",dict(**info,n=n,rows=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    check(p.parse_args())
