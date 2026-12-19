"""Identify where a screen reply first diverges from the direct letter response.

Synthetic windows only. The tap never writes to model or simulator state.
A replay uses the actual observed inputs, including earlier mistakes.
"""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
import assembly
import checkpoint as ck
from fit_mature import parent_check
import mirror_visits as grader
import mirror_window as ui
import penpal as pp
import recall_test as r
from trainer import now
import thread_memory as t


def choose(deck):
    first={}
    for j,d in enumerate(deck):
        if d["length"] in (3,7):
            first.setdefault((d["role"],d["length"]),j)
    assert len(first)==12
    return list(first.values())


def earliest(left,right):
    for j,(a,b) in enumerate(zip(left,right)):
        if a!=b:
            return j
    return None if len(left)==len(right) else min(len(left),len(right))


class Tap:
    def __init__(self):
        self.steps=[]

    def __call__(self,module,args,result):
        sense,st,rail,on=args
        after,score,_=result
        assert rail.ndim==3 and rail.shape[1]==on.shape[1]==1
        index=slice(t.PREVIOUS,t.PREVIOUS+t.CONTACTS)
        before=st.lkey[:,index]
        drift=(before-after.lkey[:,index]).abs().sum(1)
        self.steps.append((sense[:,0].clone(),rail[:,0].clone(),on[:,0].clone(),
                           score[:,0].argmax(1).clone(),drift))

    def collect(self):
        assert len(self.steps)==ui.TICKS
        return tuple(torch.stack(x,1) for x in zip(*self.steps,strict=True))


def observe(net,pad,page):
    st=ui.begin(net,page)
    probe=Tap()
    hook=net.core.register_forward_hook(probe)
    rows=[]
    try:
        for _ in range(ui.TICKS):
            st,x=ui.step(net,pad,page,st)
            rows.append(x)
    finally:
        hook.remove()
    return st,torch.stack(rows,1),probe.collect()


def pack(x,on):
    return pad_sequence([z[m] for z,m in zip(x,on,strict=True)],batch_first=True)


def intervened(core,tape):
    sense,letters,on,top,drift=tape
    lengths=on.long().sum(1)
    assert lengths.min()>0
    live=torch.arange(lengths.max())[None]<lengths[:,None]
    eye=pack(sense,on)
    x=pack(letters,on)
    exact=F.one_hot(x.argmax(2),x.shape[-1]).float()
    h=torch.cat((eye,eye,torch.zeros_like(eye)))
    u=torch.cat((x,exact,exact))
    take=live.repeat(3,1)
    # No re-render, no labels. Replay just the observed sequence three ways.
    out=core(h,core.initial(len(h)),u,take)[1].argmax(2)
    return pack(top,on),out.chunk(3),live


def conversation(core,deck):
    prompts=[row["turns"][0][0][3:-4] for row in deck]
    assert all("Q: "+p+"\nA: "==row["turns"][0][0] for p,row in zip(prompts,deck,strict=True))
    replies=[{} for _ in prompts]
    for length in sorted(set(map(len,prompts))):
        which=[i for i,p in enumerate(prompts) if len(p)==length]
        questions=[prompts[i] for i in which]
        cold=core.initial(len(which))
        warm,initial=r.turn(core,cold,"Hello.")
        for key,before in [("cold",cold),("warm",warm)]:
            _,texts=r.turn(core,before,questions)
            for i,hello,answer in zip(which,initial,texts,strict=True):
                replies[i][key]=answer
                replies[i]["hello"]=hello
    return replies


def evidence(pad,indices,profiles,rows,trace,tape,outputs,spoke):
    sense,letters,on,top,drift=tape
    original,ablations,mask=outputs
    events=dict(zip(ui.EVENTS,trace.unbind(-1),strict=True))
    for i,j in enumerate(indices):
        row=rows[i]
        q,wanted=profiles[i]["turns"][0]
        assert wanted==row["wanted"]
        ticks=on[i]
        prompt=events["read"][i].bool()
        back=events["feedback"][i].bool()
        stop=events["stop"][i].bool()
        asked,choices=letters[i],letters[i].argmax(-1)
        exact=F.one_hot(choices,asked.shape[-1]).float()
        delta=(asked-exact).abs().amax(1)
        reported=events["heard"][i][back].long()
        inputs=choices[back]
        def text(indices):
            return "".join(pad.charset[int(z)] for z in indices)
        heard=text(choices[prompt])
        delivered=row["seen"]
        # Compare with delivered bytes. Clean overflow can still supply
        # attempted feedback after the field has reached its limit.
        report_back=text(inputs)
        until=min(len(report_back),len(delivered))
        same_first=report_back[:until]==delivered[:until]
        active=mask[i]
        full=original[i][active]
        record=dict(i=j,wanted=wanted,prompt=q,heard=heard,shown=delivered,voltage=row["voltage"],
                   cause=row["first"],typed=row["complete"],ticks=int(ticks.sum()),
                   read=heard==q,echo=report_back,echo_same=report_back==delivered,
                   echo_prefix=same_first,extra_echo=len(report_back)-len(delivered),
                   confused=int((reported!=inputs).sum()),
                   clock=int((ticks^(prompt|back|stop)).sum()),
                   idle_drift=float(drift[i][~ticks].sum()),max_input=float(delta[ticks].max()),
                   nonunit=int(((delta>1.e-6)&ticks).sum()),sensory=float(sense[i][ticks].abs().max()),
                   first=earliest(row["voltage"],wanted),**spoke[i])
        # First answer is predicted by the last prompt beat, all later
        # predictions by feedback beats. Ignore the final stop strobe.
        tail=(ticks&~stop).nonzero().flatten()
        if not (heard==q and len(tail)>=len(q) and not record["clock"]):
            record["aligned"]=False
        else:
            used=(~stop)[ticks].clone()
            used[:len(q)-1]=False
            extract=lambda z:text(z[used][z[used]!=0])
            record["aligned"]=extract(full)==row["voltage"]
            for label,matrix in zip(("packed","onehot","dark"),ablations,strict=True):
                compared=matrix[i][active]
                record[label]=extract(compared)
                record[label+"_flips"]=int((compared!=full).sum())
        yield record


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net,d=assembly.load(a.checkpoint,"cpu")
    kind=d["config"]["stage"].removeprefix("rehearse_")
    assert kind in ("dock","trailline","folio","reline","relink","case","salute","caser","greet")
    prior=parent_check(a.checkpoint,kind+".json")
    seed=net.core.seed
    assert seed==prior["seed"]
    deck=pp.subjects()
    ids=choose(deck)
    pad=pp.Pad("cpu")
    page=ui.sheet(pad,[v["turns"][0][0] for v in deck],pp.ORIGIN,"clean",ui.palette(pad))
    meta=dict(checkpoint=a.checkpoint,sha256=prior["sha256"],seed=seed,kind=kind,origin=pp.ORIGIN,
         indices=ids,frame=pp.hash_tensor(page.frame),ticks=ui.TICKS,device="cpu",
         updates=0,os_input=False,usd=0.)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**meta,sources=ck.source(),at=now()))
    start=time.perf_counter()
    group=pp.take(page,torch.tensor(ids))
    profiles=[deck[i] for i in ids]
    questions,expected=zip(*(z["turns"][0] for z in profiles),strict=True)
    final,trace,tape=observe(net,pad,group)
    grades=grader.measure(pad,"clean",0,trace,list(expected),list(questions),final,group.when.tolist())
    outputs=intervened(net.core,tape)
    replies=conversation(net.core,profiles)
    rows=list(evidence(pad,ids,profiles,grades,trace,tape,outputs,replies))
    ck.record(folder/"wire.json",dict(**meta,seconds=time.perf_counter()-start,rows=rows))
    print(kind,seed,"typed, aligned, non-unit beats",*(sum(r[k] for r in rows)
          for k in ("typed","aligned","nonunit")),"exact answers",*[sum(r.get(k)==r["wanted"] for r in rows)
          for k in ("voltage","packed","onehot","dark","cold","warm")],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    run(p.parse_args())
