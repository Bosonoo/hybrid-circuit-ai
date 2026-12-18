"""Address algebra with direct character currents and known colour values.

No claim about the eye, permission, persistence in a file or device behavior.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import alias_school as school
from alias_memory import address,association,inspect,ROWS,SIZE
import assembly
import checkpoint as ck
from paper_window import Pad
from trainer import now
from weave import replay
from visit_full import fp


def score(w,k,rgb):
    accepted,pred,_,_=inspect(w,k)
    err=(pred-rgb).norm(dim=1)
    return dict(known=int(accepted.sum()),right=int(((err<.10)&accepted[:,0]).sum()),
                wrong=int(((err>=.10)&accepted[:,0]).sum()),max_error=float(err.max()))


@torch.no_grad()
def check(a):
    model,d=assembly.load(a.checkpoint,"cpu")
    assert d["config"]["stage"]=="rehearse_alias"
    seed=model.core.seed
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    info=dict(seed=seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),usd=0,os_input=False)
    ck.record(root/"settings.json",dict(**info,at=now(),sources=ck.source()))
    n=128
    gen=torch.Generator().manual_seed(school.STRESS)
    words=school.invented(school.STRESS,n*65,"stress")
    pad=Pad("cpu")
    keys=torch.cat([address(replay(model,pad,words[i:i+256])) for i in range(0,len(words),256)])
    keys=keys.view(65,n,ROWS)
    swatch=torch.from_numpy(school.ui.colour.SWATCH).float()/255.
    idx=torch.randint(10,(65,n),generator=gen)
    pigment=swatch[idx]
    other=swatch[(idx[0]+3)%10]
    zero=torch.zeros(n,ROWS,SIZE)
    w=zero.clone()
    all_yes=torch.ones(n,1,dtype=torch.bool)
    all_no=~all_yes
    rows=[]
    first=keys[0]
    y=pigment[0]
    for i in range(64):
        w=association(w,keys[i],pigment[i],all_yes)
        if i+1 not in (1,2,4,8,16,32,64):
            continue
        assert torch.equal(w,association(w,first,other,all_no))
        edit=association(w,first,other,all_yes)
        donor=association(zero,first,other,all_yes)
        contrast=association(w,first,y,all_yes)
        contrast=association(contrast,first,y,all_yes)
        trials=dict(earliest=score(w,first,y),latest=score(w,keys[i],pigment[i]),
            blank=score(zero,first,y),swapped=score(donor,first,other),
            after_three=score(contrast,first,y),replaced=score(edit,first,other),
            wrong_old=score(edit,first,y),unrelated=score(edit,keys[i],pigment[i]),
            never=score(w,keys[-1],pigment[-1]))
        if i==0:
            trials.pop("unrelated")
        rows.append(dict(count=i+1,n=n,trials=trials,maximum=float(w.abs().amax())))
    ck.record(root/"alias_stress.json",dict(**info,origin=school.STRESS,panels=rows,
          direct=True,privileged=True))
    print([(r["count"],r["trials"]["earliest"]["right"],r["trials"]["latest"]["right"],
            r["trials"]["never"]["known"],r["trials"]["replaced"]["right"]) for r in rows])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    check(p.parse_args())
