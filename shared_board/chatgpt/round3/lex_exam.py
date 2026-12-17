"""R3LEX. Ordinary streaming, same prefix with the rival word, and row controls."""
import argparse
from pathlib import Path
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from lex_world import CODE,N,make,STYLES,SALTS
from lex_cell import (Lex,TAGS,OUT,ARMS,numeric,restored,checksum,fingerprint,
                      store,run_three,prefix,show,think)


def triple(net,deck,st,j,alternate=False):
    state,y,_,choice,changed,enabled,mass=run_three(net,deck,st,j,alternate=alternate)
    assert enabled.all() if net.mode!="old" else not enabled.any()
    assert torch.isfinite(mass).all()
    return state,dict(response=y.tolist(),event=choice.tolist() if net.mode!="old" else [],
                      change=changed.int().tolist(),launched=mass.gt(.5).int().tolist())


def panel(net,w):
    st=prefix(net,w)
    key=fingerprint(numeric(st))
    other=triple(net,w,restored(st),0,True)[1]
    interventions={}
    if net.mode=="all":
        paired=torch.arange(len(w.targets))^1
        for name,b in (("exchange",st.lessons[paired]),("erase",torch.zeros_like(st.lessons))):
            modified=restored(st)._replace(lessons=b)
            interventions[name]=triple(net,w,modified,0)[1]
    assert fingerprint(numeric(st))==key
    trials=[]
    for i in range(3):
        if i==1:
            for k in (5,6):
                old=st.conductance
                st=show(net,w,st,k)[0]
                assert torch.equal(st.conductance,old)
        if i==2:
            # The same tool returns after a different visible context
            # and 32 quiet ticks. Check exact state recovery at this point.
            st=think(st,32)
            before=fingerprint(numeric(st))
            st=restored(st)
            assert before==fingerprint(numeric(st))
        st,record=triple(net,w,st,i)
        trials.append(record)
    return dict(prefix=key,opposite=other,controls=interventions,visits=trials,restore=before,
                bytes=sum(v[0].numel()*v.element_size() for v in numeric(st)))


@torch.inference_mode()
def examine(tag):
    t0=int(time.time())
    models={arm:Lex(tag,arm) for arm in ARMS}
    proof=lambda:{a:checksum(b) for a,b in models.items()}
    old=proof()
    rows=[]
    for s in SALTS:
        for k in STYLES:
            w=make(s,k)
            results={a:panel(model,w) for a,model in models.items()}
            rows.append(dict(salt=s,style=k,proof=w.proof(),arms=results))
            print(tag,s,k,int(time.time())-t0,flush=True)
    assert proof()==old
    store(OUT/CODE/(tag+"_test.json"),dict(tag=tag,models=old,started=t0,ended=int(time.time()),panels=rows))


if __name__=="__main__":
    torch.set_num_threads(1)
    c=argparse.ArgumentParser()
    c.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for t in c.parse_args().jobs:
        examine(t)
