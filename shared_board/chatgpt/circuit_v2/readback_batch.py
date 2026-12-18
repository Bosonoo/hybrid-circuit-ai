"""Pack independent small READBACK histories on the leading batch axis only.

The serial runner remains the reference. This runner neither changes the
transition nor continues one trial from the end of a neighbouring trial.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
import echo_world as echo
from fit_mature import parent_check
import mirror_window as ui
from mirror_visits import hidden,measure,tally
import readback as rb
from read_reply import conversation
from trainer import now
import type_study as ts


def concat(items):
    first=items[0]
    if isinstance(first,torch.Tensor):
        return torch.cat(items,0)
    assert all(type(x) is type(first) for x in items)
    return type(first)(*(concat(list(v)) for v in zip(*items,strict=True)))


def part(x,i,n):
    if isinstance(x,torch.Tensor):
        return x[i*n:(i+1)*n]
    return type(x)(*(part(y,i,n) for y in x))


def equal_serial(reference,record):
    error=[]
    for k in set(reference)|set(record):
        if k!="seconds" and reference.get(k)!=record.get(k):
            error.append(k)
    return sorted(error)


def teach(net,pad,origin,face,n):
    kinds=("learn",*rb.CONTROL)
    lessons=[ts.content(pad,17732027+origin,face,k,n) for k in kinds]
    joined=concat(lessons)
    bench=echo.Bench(net,pad,ts.sheets(joined)[0])
    state,tape=ts.run(bench,joined)
    bank={}
    for j,(k,task) in enumerate(zip(kinds,lessons,strict=True)):
        sample=part(state,j,n)
        study=ts.examine(net,pad,task,sample,part(tape,j,n))
        if k=="erased":
            z=sample.live
            sample=sample._replace(live=z._replace(recent=z.recent*0.,extra_ink=z.extra_ink*0.))
        bank[k]=(sample,dict(origin=origin,lesson=k,**study))
    return bank


@torch.no_grad()
def run(a):
    net,d=assembly.load(a.checkpoint,a.device)
    stage=d["config"]["stage"]
    kind=stage.removeprefix("rehearse_")
    assert kind in ("contacttime","reflect","backoff","width","distinguish","credible")
    source=parent_check(a.checkpoint,kind+".json")
    assert source["verified"]
    if kind=="credible":
        proof_parent=parent_check(source["checkpoint_parent"],"backoff.json")
        assert source["source"]==proof_parent["sha256"] and source["repeated"]
    if kind in ("width","distinguish"):
        from lineage import ancestor
        assert ancestor(source,"scriber")["scores"]["passed"]
    n,origins=rb.PANEL["check"]
    origin,=origins
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    inputs=rb.ARMS
    methods=[k if k in rb.CONTROL else "learn" for k in inputs]
    cfg=dict(seed=net.core.seed,stage=stage,checkpoint=a.checkpoint,digest=source["sha256"],
        device=a.device,n=n,origins=origins,face=a.face,ticks=ui.TICKS,arms=inputs,split="check",
        eager=False,os_input=False,usd=0,parallel=n*len(inputs),teaching=n*len(set(methods)),
        reference=a.reference)
    ck.record(folder/"settings.json",dict(**cfg,sources=ck.source(),at=now()))
    if a.reference:
        ref=ck.private(a.reference)
        old=json.loads((ref/"settings.json").read_bytes())
        assert all(old[k]==v for k,v in json.loads(json.dumps(cfg)).items()
                if k not in ("parallel","teaching","reference"))
    pad,new=rb.pads(a.device,a.face)
    start=time.perf_counter()
    bank=teach(net,pad,origin,a.face,n)
    state=concat([bank[k][0] for k in methods])
    reference=rb.personal(state.live)
    original_links=state.live.charges.links.clone()
    high_doubt=torch.zeros_like(state.live.speak)
    drift=reference.new_zeros(len(reference),dtype=torch.bool)
    reports={f"lesson_{origin}_{k}.json":b for k,(_,b) in bank.items()}
    study_seconds=time.perf_counter()-start
    proof=[hashlib.sha256() for _ in inputs]
    rows=[[] for _ in inputs]
    for turn,(text,expected) in enumerate(conversation(n)):
        cases=[rb.shown(pad,new,a.face,text,origin+turn*2017,k) for k in inputs]
        for p,(case,_) in zip(proof,cases,strict=True):
            for t in case:
                p.update(t.cpu().numpy().tobytes())
        lesson=concat([x[0] for x in cases])
        entry=ui.begin(net,lesson,state)
        assert entry.live is state.live and entry.body is state.body
        if not turn:
            gap=hidden(net,pad,lesson,entry._replace(t=lesson.reveal))
            loop=ui.Roll(net,pad,lesson,graph=True)
        state,tape=loop.run(lesson,entry)
        for j,(case,mode) in enumerate(cases):
            rows[j].append(measure(pad,mode,turn,part(tape,j,n),expected,text,
                                   part(state,j,n),case.when.tolist()))
        drift|=(rb.personal(state.live)!=reference).any(1)
        if hasattr(state.live,"doubt"):
            high_doubt=torch.maximum(high_doubt,state.live.doubt)
    final=rb.personal(state.live)
    # Measure independently of text success. CFB changes are distinct
    # from writes to the teaching contacts and personal colour rows.
    changed=(state.live.charges.links!=original_links).flatten(1).sum(1)
    ck.record(folder/"audit.json",dict(origin=origin,arms=list(inputs),n=n,
              changed=changed.tolist(),inhibition=high_doubt.flatten().tolist()))
    elapsed=time.perf_counter()-start
    for j,(arm,method,(_,mode)) in enumerate(zip(inputs,methods,cases,strict=True)):
        stats=tally(rows[j])
        stats["drift"]=int(part(drift,j,n).sum())
        stats["qualified"]=bool(bank[method][1]["passed"] and stats["passed"] and not stats["drift"])
        assert torch.equal(rb.personal(bank[method][0].live),part(reference,j,n))
        record=dict(origin=origin,arm=arm,lesson=method,mode=mode,hidden=gap,light=proof[j].hexdigest(),
            before=rb.imprint(part(reference,j,n)),after=rb.imprint(part(final,j,n)),
            summary=stats,rows=rows[j],seconds=elapsed/len(inputs))
        reports[f"turns_{origin}_{arm}.json"]=record
    discrepancies={}
    old_time=0.
    for name,record in reports.items():
        ck.record(folder/name,record)
        if a.reference:
            original=json.loads((ref/name).read_bytes())
            old_time+=original.get("seconds",0.)
            differences=equal_serial(original,record)
            if differences:
                discrepancies[name]=differences
    data=dict(seconds=elapsed,study=study_seconds,compared=len(reports) if a.reference else 0,
        previous_seconds=old_time,reference=a.reference,discrepancies=discrepancies,
        matched=not discrepancies if a.reference else None,per_arm="amortised")
    ck.record(folder/"parallel.json",data)
    print(a.name,round(elapsed,2),round(old_time,2),discrepancies,
          [x["summary"]["visits"] for x in reports.values() if "summary" in x],flush=True)
    assert not discrepancies


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",required=True)
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--reference")
    parser.add_argument("--face",type=int,choices=(2,3),default=2)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--split",choices=("check",),default="check")
    run(parser.parse_args())
