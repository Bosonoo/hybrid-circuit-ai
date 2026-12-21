"""Practice only. Use two futures of a spelling attempt to teach the earlier choice."""
from collections import Counter
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from consult_cell import currents,mixed
from consult_cases import cases,sig,COUNT
from consultr_cases import panel
from lookback_run import scene,visible,propose
from notepad_desk import codes

# Same public CONSULT cases and core labels. This revision seals the
# additional paired histories independently.
SEAL="bf1c0f8797f9c3c42cd4720bc2e17da4aec2dc1e395509f0e985b8dab27e55a7"


def examples(actor,bank,training):
    out=[]
    summary=Counter()

    def sense(r,key,h,part=None,view=False):
        msg=r[key]
        raw=visible(actor,bank,scene(r,part or key),msg,view)
        return currents(actor.net,raw,h,view)

    def enter(record,label,task):
        old,_,delayed,current=record
        out.append((old,delayed,current,label))
        summary[task]+=1

    def write_history(r):
        a=sense(r,"intro",())
        enter(a,2,"intro")
        b=sense(r,"write",a[1])
        enter(b,0,"write")
        # Practice teacher. Submit only the earlier word at the earlier
        # editor boundary. No subsequent question or answer is fed here.
        h=b[1]
        for tick in [2,*actor.port.encode(codes(r["origin"])),3]:
            _,h=actor.net(torch.tensor([[tick]]),h)
        label=sense(r,"quiet",h)
        enter(label,2,"quiet")
        c=sense(r,"edit",h)
        enter(c,2,"edit")
        d=sense(r,"check",c[1])
        enter(d,1,"check")
        e=sense(r,"read",c[1])
        enter(e,3,"read")
        enter(sense(r,"origin",e[1],"read",True),1,"printed")
        return h

    for j in range(0,COUNT,2):
        group=training[j:j+2]
        start=[write_history(t) for t in group]
        for i,r in enumerate(group):
            for variation in ('normal','erased'):
                h=mixed(start[i],variation,start[i^1])
                first=sense(r,"ask",h,"check")
                second=sense(r,"origin",first[1],"check",True)
                direct=propose(actor,first[1])==(r["origin"],True)
                read=propose(actor,second[1])==(r["origin"],True)
                label=3 if read and not direct else 1
                enter(first,label,variation+("_read" if label==3 else "_chat"))
                enter(second,1,"page")
                summary[variation+"_direct"]+=int(direct)
                summary[variation+"_seen"]+=int(read)
                summary[variation+"_both_fail"]+=int(not (direct or read))
                summary[variation+"_harm"]+=int(direct and not read)
            for k in ("side","revision"):
                middle=sense(r,k,start[i],"edit")
                enter(middle,2,k)
                question=sense(r,"ask",middle[1],"check")
                revised=k=="revision"
                want=r["current"] if revised else r["origin"]
                can=propose(actor,question[1])==(want,True)
                exposed=sense(r,"origin",question[1],"check",True)
                ok=propose(actor,exposed[1])==(want,True)
                act=3 if not revised and not can and ok else 1
                enter(question,act,k+("_read" if act==3 else "_chat"))
                summary[k+"_direct"]+=int(can)
                summary[k+"_seen"]+=int(ok)
    data=[torch.cat(batch,0) for batch in zip(*[v[:3] for v in out],strict=True)]
    assert all(torch.isfinite(v).all() for v in data)
    target=torch.tensor([v[-1] for v in out])
    assert len(data)==3 and len(out)==COUNT*15
    return (*data,target),dict(summary)
