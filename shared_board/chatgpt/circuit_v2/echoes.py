"""Direct name-current contradictions on fresh synthetic language.

The reader is an examiner. No token labels or reply spans are available to
the contact mechanism. Its input after reset is exactly the initial charge.
An incorrect top current is a conflict, not necessarily the final prediction.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F
import hashlib
import assembly
import checkpoint as ck
import release
from salute import Reply,p
from visit_full import fp
from trainer import now


ORIGINS=(24110023,24110024)
READERS=48
LENGTH=4097
OFFSET=p.t.PREVIOUS


def separator(trace,symbol,valid):
    """First contact of the line trace discharges on a valid newline."""
    quiet=(trace==0.).all(1)
    return quiet&(symbol[:,0]>.5)&valid


def clear(contact,reset):
    return torch.where(reset[:,None],0.,contact)


def sequence(core,x):
    # Yoke the two copies to exactly the same valid text.
    b=len(x)
    ids=x.repeat(2,1)
    key=core.initial(b*2).lkey
    assert key[:,OFFSET:].count_nonzero()==0
    live=torch.ones(2*b,dtype=torch.bool)
    variant=torch.arange(2*b)>=b
    marks=[]
    outputs=[]
    for j in range(x.shape[1]-1):
        z=F.one_hot(ids[:,j],p.t.VOCAB).float()
        edge=separator(key[:,p.z.CUT:p.z.CUT+p.z.WIRES],z,live)
        expected=ids[:,j]==0
        if j:
            expected&=ids[:,j-1]==0
        assert torch.equal(edge,expected)
        contact,drive,force=core.contact(key,z,live)
        before=contact.ne(0.).any(1)
        contact=clear(contact,edge&variant)
        after=contact.ne(0.).any(1)
        key=torch.cat((key[:,:OFFSET],contact),1)
        use=force[:,0]>0
        peak=drive.argmax(1)
        outputs.append(torch.where(use,peak,-1))
        marks.append(torch.stack([edge,edge&before,edge&after],1))
    signals=torch.stack(outputs,1).view(2,b,-1)
    counts=torch.stack(marks,1).view(2,b,-1,3).sum((1,2))
    return signals,counts


def rows(dw,x,spans,signal):
    values=[]
    examples={}
    for b,seq in enumerate(spans):
        text=dw.decode(x[b].tolist())
        for row in seq.tolist():
            lo,hi,skill,kind,known,changes,gap,session,*_=row
            prompt=text[:lo-4].split("\n")[-1]
            reply=text[lo:hi]
            assert text[lo-4:lo]=="\nA: " and prompt.startswith("Q: ")
            category=dw.SKILLS[skill]
            turn=dw.TURNS[kind] if known else "unknown"
            group=classify(prompt,reply)
            target=x[b,lo:hi]
            pred=signal[:,b,lo-1:hi-1]
            use=pred>=0
            false=(pred!=target)&use
            ok=(pred==target)&use
            values.append(dict(skill=category,turn=turn,group=group,
                changed=bool((pred[0]!=pred[1]).any()),trials=1,
                before=int(use[0].any()),after=int(use[1].any()),
                wrong=int(false[0].any()),remain=int(false[1].any()),
                conflicts=int(false[0].sum()),residual=int(false[1].sum()),
                lost=int((ok[0]&~ok[1]).any()),new=int((~false[0]&false[1]).any())))
            for i,version in enumerate(("before","after")):
                key=(version,category,turn,group)
                if not false[i].any() or key in examples:
                    continue
                j=int(false[i].int().argmax())
                examples[key]=dict(reader=b,session=session,turn=turn,skill=category,group=group,
                      arm=version,offset=j,question=prompt,want=reply.strip(),
                      predicted=dw.decode([int(pred[i,j])]),actual=reply[j])
    return values,list(examples.values())


def classify(prompt,reply):
    if "name" in prompt or "called" in prompt or "name" in reply:
        if prompt.startswith("Q: Actually,"):
            return "actually"
        if prompt.startswith("Q: No,"):
            return "no"
        if prompt.startswith("Q: What"):
            return "question"
        if prompt.startswith("Q: My "):
            return "first"
        return "other name"
    return "other"


def summary(records):
    groups=defaultdict(Counter)
    for row in records:
        vals={k:v for k,v in row.items() if type(v) in (int,bool)}
        for group in ("all","skill/"+row["skill"],"turn/"+row["turn"],
                      row["skill"]+"/"+row["turn"]+"/"+row["group"]):
            groups[group].update(vals)
    return dict(groups)


def score(counts,groups):
    all_=groups["all"]
    limit=max((z["remain"]/z["trials"] for k,z in groups.items()
               if k.startswith("skill/") and z["trials"]>=50),default=0.)
    unknown=groups["turn/unknown"]
    assert counts[0][0]==counts[1][0]>0
    return dict(worst=limit,improved=2*unknown["remain"]<=unknown["wrong"],
                progress=4*all_["residual"]<=all_["conflicts"],
                empty=counts[1][-1]==0,clean=all_["lost"]==0,
                good=limit<.01)


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    net,job=assembly.load(args.checkpoint,"cpu")
    assert job["config"]["stage"]=="rehearse_greet" and type(net.core) is Reply
    seed=net.core.seed
    out=ck.private(args.name)
    out.mkdir(exist_ok=False)
    dw=release.legacy().dw
    ck.record(out/"settings.json",dict(seed=seed,checkpoint=args.checkpoint,at=now(),
          sha256=fp(args.checkpoint),sources=ck.source(),device="cpu",reads=READERS,
          length=LENGTH,origins=ORIGINS,usd=0,updates=0,os_input=False))
    for deck,turns,origin in zip(("fresh","long"),(dw.PRACTICE_TURNS,dw.LONG_TURNS),ORIGINS,strict=True):
        started=time.perf_counter()
        ids,spans=dw.readers(origin,READERS,LENGTH,turns,spans=True)
        x=torch.from_numpy(ids).long()
        signals,counts=sequence(net.core,x)
        records,examples=rows(dw,x,spans,signals)
        stats=summary(records)
        gates=score(counts.tolist(),stats)
        ck.record(out/(deck+".json"),dict(deck=deck,seed=seed,origin=origin,
               text=hashlib.sha256(x.numpy().tobytes()).hexdigest(),
               totals=counts.tolist(),groups=stats,examples=examples,gates=gates,
               seconds=time.perf_counter()-started))
        print(seed,deck,stats["all"],gates,flush=True)
    ck.record(out/"done.json",dict(seed=seed,decks=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--name",required=True)
    parser.add_argument("--checkpoint",required=True)
    run(parser.parse_args())
