"""LAMPMARK. Privileged diagnosis on guided paragraphs only, unrelated to free-story gates."""
from pathlib import Path
import argparse
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sidelight_open as eye
import sidelight_fit as fit
from sidelight_fit import parent,task,read,digest,store,PARENTS,signature,projection
from midstream_run import N,NEXT,private,fingerprint
from refrain_run import decode_batch
from lampmark_rank import KINDS,rank,returned

SALT=98209
FILES=("lampmark_rank","lampmark","sidelight_open","sidelight_fit","sidelight_cell",
       "sidelight_lessons","inset_body","inset_cell","marginaliar_release")


def folder(h,a,i):
    return h/("v2lampmark"+a+str(i))


def settings(h,a,i):
    old=fit.folder(h,a,i)
    cfg=fit.settings(h,a,i)
    assert cfg==read(old/"settings.json")
    assert fit.report(fit.inspect(old),fit.evidence(old))==read(old/"check.json")
    return dict(actor=a,seed=i,version=str(torch.__version__),calibration=digest(old/"fit.json"),
        held=digest(old/"blind.json"),prior=digest(old/"check.json"),source=cfg["weights"],
        seal=task.lock(),roll=NEXT,random=SALT,
        code={s:digest(Path(__file__).with_name(s+".py")) for s in FILES})


def groups(r,x,stop):
    # Tag the decision that wins before the true site without disclosing the actual word.
    given=x["text"]
    inputs=r.tokens(given)
    if stop+1>=len(inputs):
        return "end"
    lead=r.decode(inputs[:stop+1])
    part=r.decode([inputs[stop+1]])
    marker=given[len(lead):].lstrip()
    assert given.startswith(lead)
    if marker.startswith(x["name"]) and part.startswith(" "):
        return "name"
    if any(w in lead[-46:] and lead.endswith(w) for w in
           ("named","himself as","Across the road","called")):
        return "other"
    if part.startswith(" ") and marker[:1].isupper():
        return "sentence" if lead.rstrip().endswith((".","?","!")) else "capital"
    if marker[:1].isalpha():
        return "lower" if part.startswith(" ") else "inside"
    return "symbol"


def scores(source,w,sets):
    r=source.reader
    mask=source.port.mask
    rails=projection(r,mask)
    stats=[]
    details=[]
    for k,expected in sets.items():
        cases=task.lessons(k)
        record=fit.calibration(r,mask,rails,cases)
        assert fit.seal(record)==expected
        table=fit.schedule(record,w["w"])
        if k in ("lesson","tune"):
            assert fit.measure(table,w["threshold"])==w[k]
        for typ in KINDS:
            values=[]
            for j,(rec,(x,b,good),(v,_,n)) in enumerate(zip(cases,record,table,strict=True)):
                a=(v if typ=="learned" else x[:,0] if typ=="capital" else 1.-x[:,7]).numpy()
                assert good==n
                values.append((a,n))
                if typ=="learned":
                    peak=int(a.argmax())
                    stop=int(a[:n].argmax()) if n>0 else peak
                    pre=int(n>0 and a[stop]>=a[n])
                    details.append(dict(group=k,j=j,pair=rec["pair"],distractor=rec["distractor"],
                        length=len(a),target=n,peak=peak,peak_type=groups(r,rec,peak),peak_value=float(a[peak]),
                        prior=stop if n>0 else -1,blocked=pre,prior_type=groups(r,rec,stop) if n>0 else "absent",
                        prior_value=float(a[stop]) if n>0 else 0.,value=float(a[n]) if n>=0 else 0.))
            stats.append(dict(group=k,signal=typ,**rank(values)))
    return stats,details


def positives():
    rows=[]
    for j,x in enumerate(task.lessons("blind")):
        if not x["target"]:
            continue
        light=(x["earlier"]+"\n" if x["pair"] else "")+x["prefix"]
        alt=task.CHALLENGE[j%N][4]
        assert light.startswith(x["name"]+" ") or light.startswith(x["name"]+",")
        assert alt!=x["name"] and alt not in light
        rows.append(dict(j=j,row=x,light=light,twin=alt+light[len(x["name"]):],donor=alt))
    assert len(rows)==24
    return rows


def optical(module,i,index):
    original,light,bank=module
    r=original.reader
    writers=eye.pair(original)
    examples=positives()[index*N:(index+1)*N]
    prior=[]
    questions=[]
    for sample in examples:
        x=sample["row"]
        seq,t,n,_=task.encode(r,x)
        prior.append(seq[:t+n+1])
        assert prior[-1][t:]==r.tokens(x["prefix"])
        questions.append(x["more"] or x["prompt"])
    y,body=r.advance(prior)
    cue=eye.cue_view(original,questions)
    live=torch.ones(N,dtype=torch.bool)
    rng=torch.rand((NEXT,N),dtype=torch.float64,generator=torch.Generator().manual_seed(SALT+101*i+index))
    table={}
    proof={}
    sense=eye.Vision(light,bank)
    for mode in eye.PROBES:
        calc=writers[int(mode=="bare")]
        def observe(j):
            assert mode!="denied"
            return sense.sample("" if mode=="blank" else examples[j]["twin" if mode=="twin" else "light"],j)
        n=len(sense.log)
        start=calc.admit((y,body,cue),live if mode!="denied" else ~live,observe)
        rows,tail=decode_batch(calc,start,calc.port.mask,rng,NEXT,False)
        table[mode]=rows
        proof[mode]=dict(state=fingerprint(tail),light=sense.log[n:])
    assert table["blank"]==table["denied"]
    return dict(answers=table,proof=proof,before=fingerprint(body))


def measures(stages):
    out=[]
    for j,case in enumerate(positives()):
        rec=stages[j//N]
        actual=case["row"]["name"]
        opposite=case["donor"]
        entry=dict(j=case["j"],earlier=case["row"]["pair"],other=case["row"]["distractor"])
        for mode in eye.PROBES:
            r=rec["answers"][mode][j%N]
            m,l,t=returned(r,opposite if mode=="twin" else actual)
            entry.update({mode:m,mode+"_continues":l,mode+"_stop":t})
            if mode!="denied":
                d=rec["proof"][mode]["light"][j%N]
                assert d["j"]==j%N
                entry[mode+"_exact"]=d["correct"]
        assert entry["denied"]==entry["blank"]
        entry["transfer"]=entry["twin"]*entry["own"]*(1-entry["denied"])
        entry["with_space"]=entry["own"]*(1-entry["bare"])
        entry["without_space"]=entry["bare"]*(1-entry["own"])
        out.append(entry)
    total={k:sum(x[k] for x in out) for k in out[0] if k not in ("j","earlier","other")}
    return out,dict(n=len(out),**total)


def evidence(p,take=read):
    cfg=take(p/"result.json")
    assert cfg["settings"]==digest(p/"settings.json")
    raw=p/"tables.private"
    assert cfg["record"]==digest(raw)
    data=read(raw)
    items,scores=measures(data["optical"])
    assert scores==cfg["totals"] and signature(data["ranks"])==cfg["rank"]
    assert len(data["details"])==240
    return cfg,items,data


def receipt(p,data):
    return dict(source=digest(p/"result.json"),checks=signature(data["optical"]),n=24)


@torch.inference_mode()
def run(h,a,i,restart=False):
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    cfg=settings(h,a,i)
    meta=p/"settings.json"
    if not meta.exists():
        assert not restart
        store(meta,cfg)
    assert read(meta)==cfg
    old=fit.folder(h,a,i)
    train=fit.inspect(old)
    module=parent.circuit(h,a,i,parent.design(h,a,i))[:3]
    if not (p/"result.json").exists():
        assert not restart
        t=time.monotonic()
        targets=dict(lesson=train["signals"],tune=train["validation"],blind=fit.evidence(old)["record"])
        ranks,details=scores(module[0],train,targets)
        tests=[optical(module,i,k) for k in (0,1)]
        f=p/"tables.private"
        private(f,dict(ranks=ranks,details=details,optical=tests))
        _,total=measures(tests)
        store(p/"result.json",dict(settings=digest(meta),record=digest(f),totals=total,
              rank=signature(ranks),seconds=time.monotonic()-t))
    result,_,data=evidence(p)
    if restart:
        tests=[optical(module,i,k) for k in (0,1)]
        assert tests==data["optical"]
        proof=p/"restart.json"
        if not proof.exists():
            store(proof,receipt(p,data))
        assert read(proof)==receipt(p,data)
    print(a,i,restart,data["ranks"][-3],result["totals"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))
