"""DILUTION. Fixed reader, actual unassisted answer and examiner-only matrix audit."""
from collections import defaultdict
from pathlib import Path
import argparse
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from dilution_cell import (MODELS,ARCHIVE,COUNTS,REPEATED,COUNT,EPS,Measured,units,decks,
                          CAP,OTHER,LONG)
from wholeword_run import (create,code,save,batches,generate,read,signature,digest,listen,
                            raw_weights,group_by_turns,VARIANTS,directory)
from wordtrace_run import attributed,inspect_case,answer

SEAL="00b8c5ad9c5ecde3fdf3a9128b84ef99dc423543556e74a590eeb3fe5409d42d"


def dest(root,arm,i):
    return root/("v2dilution"+arm+str(i))


def settings(root,arm,i,lock):
    assert signature(lock)==SEAL
    p=directory(root,arm,i)
    return dict(arm=arm,seed=i,course=SEAL,ref=lock["reference"],copies=COUNT,
        source=digest(p/"settings.json"),graded=digest(p/"check"/"result.json"),
        verified=digest(p/"check"/"restart.json"),eps=EPS,cap=CAP,ordinary=OTHER,
        code={n:digest(Path(__file__).with_name(n+".py")) for n in
             ("dilution_cell","dilution_run","wordtrace_run","wholeword_cell","wholeword_run",
              "wholeword_course","wholeword_cases","wholeword_train")})


def advance(body,port,nets,methods,reference,turn,old,last,repeat_line):
    # The entire utterance and past state are the only policy inputs.
    # Repetition is an examiner intervention limited to one diagnostic branch.
    lines=batches(turn)
    lookup={(mode,m):Measured(net,reference,m,repeat_line)
            for mode,net in nets.items() for m in methods}
    blocks=defaultdict(list)
    for j,s in enumerate(lines):
        blocks[0 if not old else len(port.encode(s))].append(j)
    inv=torch.argsort(torch.tensor([j for q in blocks.values() for j in q]))
    head,ready=listen(body,port,lookup,lines,old,last)
    return head,{k:ready[k,"live"] for k in lookup},{k:v.finish(inv) for k,v in lookup.items()}


def initial(reader,sample,item):
    # Decode only after the full generation. An early stop is an error unless
    # all required pieces have already appeared. A timeout is always wrong.
    label=item["target"]
    tag=answer(reader,sample,item)
    seq=sample["ids"]
    form=reader.decode(seq[:-1] if seq[-1]==3 else seq)
    alt=int(seq[-1]==3 and "alternate" in item and form==item["alternate"])
    wanted=[] if not label else list(map(int,reader.tokens(label)))+[3]
    err=next((q for q,(x,y) in enumerate(zip(seq,wanted)) if x!=y),min(len(seq),len(wanted)))
    index=-1 if seq==wanted or not wanted else err
    return dict(**tag,masked=sample["blocked"],opposite=alt,first=index,
              ids=signature(seq))


def batch(reader,port,nets,ref,lines,key):
    methods=COUNTS+REPEATED if key==str(LONG[0]) else COUNTS
    columns=list(zip(*lines,strict=True))
    prior={}
    states=[]
    traces=[]
    for u,turn in enumerate(columns):
        head,prior,trace=advance(reader.net,port,nets,methods,ref,turn,prior,
                       u==len(columns)-1,u==len(columns)-2)
        states.append(prior)
        traces.append(trace)
    results={}
    for (mode,m),st in prior.items():
        values,finish,_=generate(reader.net,port.mask,nets[mode],head,st,OTHER if key=="other" else CAP)
        archived=[a[mode,m] for a in states]
        observed=[a[mode,m] for a in traces]
        weights,beta,error=attributed(observed,archived)
        if m=="invariant":
            assert code(st)==code(prior[mode,"scale"])
            assert all(torch.equal(x,y) for a in traces
                       for x,y in zip(a[mode,m],a[mode,"scale"],strict=True))
            assert values==results[mode,"scale"][0] and finish==results[mode,"scale"][1]
        results[mode,m]=(values,finish,weights,beta,error,observed)
    return results


def grade(reader,key,cases,samples,old):
    out=[]
    for (mode,m),bundle in samples.items():
        values,finish,weights,beta,error,observed=bundle
        for j,(case,sample) in enumerate(zip(cases,values,strict=True)):
            row=initial(reader,sample,case)
            if m=="raw" and old:
                expected=old[j][mode]
                assert all(sample[k]==expected[k] for k in sample)
            r=dict(variant=mode,method=m,index=case["entry"],field=case["field"],**row,
                   unchanged=int(sample["ids"]==samples[mode,"raw"][0][j]["ids"]),max_error=error)
            if key not in ARCHIVE:
                marks=inspect_case(case,j,weights,beta,row["first"])
                noise=observed[-2].keep[j].tolist()
                r.update(keep=noise,trial=case["trial"],side=case["index"],branch=case["branch"],
                         exposure=case["length"],style=case["style"],
                         **{a:marks[a] for a in ("deposit","before","surviving","read","rival",
                               "installed","remained","available","dominates","clear")})
            out.append(r)
    return out


def run(root,arm,i):
    panels,lock=decks(root)
    setup=settings(root,arm,i,lock)
    path,reader,port,nets,cfg,job=create(root,arm,i)
    assert digest(path/"answers.private")==read(path/"result.json")["outputs"]
    archived=read(path/"answers.private")
    target=dest(root,arm,i)
    target.mkdir(exist_ok=True)
    save(target/"settings.json",setup)
    evidence={}
    for key,rows in panels.items():
        name=target/(key+".json")
        if not name.is_file():
            start=time.monotonic()
            records=[]
            for ids in group_by_turns([r["turns"] for r in rows]):
                cases=[dict(rows[j],entry=j) for j in ids]
                samples=batch(reader,port,nets,lock["reference"],[r["turns"] for r in cases],key)
                prior=[archived[key][j] for j in ids] if key in ARCHIVE else []
                records.extend(grade(reader,key,cases,samples,prior))
            assert all(raw_weights(net)==job[k] for k,net in nets.items())
            elapsed=time.monotonic()-start
            save(name,dict(panel=key,settings=signature(setup),rows=records,seconds=elapsed))
            print(arm,i,key,len(records),round(elapsed,2),flush=True)
        assert read(name)["settings"]==signature(setup)
        evidence[key]=digest(name)
    save(target/"result.json",dict(cfg=signature(setup),evidence=evidence))


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("root",type=Path)
    cmd.add_argument("arm",choices=MODELS)
    cmd.add_argument("seed",type=int,choices=(1,2,3))
    a=cmd.parse_args()
    with torch.inference_mode():
        run(a.root,a.arm,a.seed)
