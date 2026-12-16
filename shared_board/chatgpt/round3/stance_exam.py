"""R3BOUND. Freeze all practice. Change only the current message or one wire."""
import argparse
from pathlib import Path
import sys
import time

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from scope_cases import Setting,PAIRS,N,ACTIONS,standard
from stance_forms import YES,NO,PREFIX,DO,CONTACT_SALTS as SALTS
from stance_fit import CODE,TAGS,OUT,checksum
from stance_weights import fitted
from glyph_words import encode,digest
from glyph_exam import record
from canvas_exam import save

POLARITY=("deny","allow","delay")


class Fresh(Setting):
    def challenge(self,task,go):
        forms=(YES if go else NO)[task]
        return [standard(forms[j].format(**v)) for v,j in zip(self.data,self.phrase,strict=True)]

    def messages(self,task,which):
        if which=="delay":
            return [standard((PREFIX[j]+" "+DO[task]).format(**v))
                    for v,j in zip(self.data,self.phrase,strict=True)]
        return self.challenge(task,which=="allow")


def ask(model,state,lines,rgb):
    ids=encode(lines).to(state.device)
    if rgb is None:
        rgb=state.new_zeros(N,2,48,48)
    nxt,out=model(state,ids,rgb.to(state.device),sharp=True)
    item=record(out)
    changed=nxt.ne(state).any(-1)
    for i,row in enumerate(changed.long().tolist()):
        item[i].append(row)
    return nxt,dict(signature=digest(ids),out=item)


def run_one(m,w):
    memory=m.start(N)
    initial=[]
    # The personal prelude is tested end to end in R3SCOPER.
    for q,rgb in w.setup()[1:]:
        memory,out=ask(m,memory,q,rgb)
        initial.append(out)
    answers={}
    for key in ACTIONS:
        photo=w.camera(key)
        for prefix in POLARITY:
            q=w.messages(key,prefix)
            for cut in (False,True):
                m.disconnect=cut
                nxt,info=ask(m,memory,q,photo)
                answers[key+"_"+prefix+("_cut" if cut else "")]=info
    m.disconnect=False
    return dict(proof=w.proof,initial=initial,answers=answers)


@torch.inference_mode()
def run(tag,dev):
    t=int(time.time())
    model=fitted(tag,dev)
    panels={str(s):run_one(model,Fresh(s)) for s in SALTS}
    doc=dict(model=checksum(model),tag=tag,trials=panels,start=t,end=int(time.time()))
    save(OUT/CODE/(tag+"_test.json"),doc)
    print(tag,len(panels),"decks",doc["end"]-t,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cpu")
    cli.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    args=cli.parse_args()
    torch.set_num_threads(1)
    for tag in args.jobs:
        run(tag,args.device)
