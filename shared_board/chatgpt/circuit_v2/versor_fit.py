"""VERSOR. Restore both prior lessons, then counterbalance the examples."""
from pathlib import Path
import torch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import versor_cases as edit
import verso_run as before
import verso_fit as orig
from verso_fit import old
from verso_fit import (read,store,digest,signature,task,source,ex,N,sheets,
        ascii_light,prepare_rows,args,restore)


def folder(h,a,i,k):
    return h/("v2versor"+k+a+str(i))


def config(h,a,i,k,get=read):
    ref=orig.folder(h,a,i,k)
    first=before.folder(h,a,i,k)
    cfg=get(ref/"settings.json")
    receipt=get(first/"restart.json")
    assert get(first/"settings.json")==before.config(h,a,i,k,get)
    assert receipt==before.proof(first,get(first/"result.json"),get(ref/"result.json")["paired"])
    return dict(cfg,parent_run=digest(first/"restart.json"),version2=edit.lock(),
           changed={f:digest(Path(__file__).with_name(f+".py")) for f in ("versor_cases","versor_fit")})


@torch.no_grad()
def screen(writer,lights,tiles,field,data):
    out=[]
    for first in range(0,len(data),N):
        rows=data[first:first+N]
        pages=[x["page"] for x in rows]
        display=source.Display(lights,tiles,0,[pages,pages])
        sight=[display.read("own",j) for j in range(N)]
        eye=sheets([writer.pins.encode(line) for line in sight])
        bank=field.deposit(*eye)
        for what in task.ROLES:
            query=sheets([writer.pins.encode(ascii_light(u["questions"][what])) for u in rows]).x
            sample=field.attend(bank,query)
            raw=field.currents(sample)[0]
            for j,x in enumerate(rows):
                detail=task.examine(sample,x["page"],sight[j],j,x[what],x["name"],writer.pins,eye,raw)
                out.append(dict(j=x["j"],side=x["side"],what=what,**detail,
                        rendered=display.info["own",j]["exact"],source=signature(x)))
    return out


def compile_result(p,cfg,blocks,prior,get=read):
    proofs=dict(prior=digest(prior/"real.json"))
    for m in ex.MODES:
        data=get(p/(m+".json"))
        assert data["arm"]==m and data["settings"]==signature(cfg) and data["replay"]
        assert data["stats"][-1]["step"]==ex.STEPS
        proofs[m]=digest(p/(m+".json"))
    topics={suite:{} for suite in edit.SUITES}
    for kind in edit.KINDS:
        for suite in edit.SUITES:
            doc=blocks[kind,suite]
            assert doc["fit"]==proofs[kind]
            topics[suite][kind]=ex.diagnostic(doc["data"])
    assert blocks["prior","earlier"]["data"]==get(prior/"real_pairs.json")["data"]
    return dict(fits=proofs,pairs=topics,setup=signature(cfg),
          samples=signature([blocks[k,s] for k in edit.KINDS for s in edit.SUITES]))


def run(h,a,i,k,restart=False):
    cfg=config(h,a,i,k)
    p=folder(h,a,i,k)
    ref=orig.folder(h,a,i,k)
    p.mkdir(exist_ok=True)
    path=p/"settings.json"
    if not path.exists():
        assert not restart
        store(path,cfg)
    assert read(path)==cfg
    writer,light,tiles=orig.world(h,a,i,k)
    if not restart:
        with torch.no_grad():
            tensors=prepare_rows(writer.pins,edit.practice())
        for mode in ex.MODES if i%2 else ex.MODES[::-1]:
            if not (p/(mode+".json")).exists():
                old.fit(p,cfg,tensors,mode)
    blocks={}
    suite=edit.challenges()
    for mode in edit.KINDS:
        sub,kind=(ref,"real") if mode=="prior" else (p,mode)
        field=restore(sub,read(sub/"settings.json"),kind)
        for frame,cases in suite.items():
            rows=screen(writer,light,tiles,field,cases)
            item=dict(fit=digest(sub/(kind+".json")),data=rows)
            dest=p/(mode+"_"+frame+".json")
            if not restart and not dest.exists():
                store(dest,item)
            assert read(dest)==item
            blocks[mode,frame]=item
    packet=compile_result(p,cfg,blocks,ref)
    path=p/"result.json"
    if not restart and not path.exists():
        store(path,packet)
    assert read(path)==packet
    if restart:
        proof=dict(source=digest(path),checked=packet["samples"],count=1152)
        if not (p/"restart.json").exists():
            store(p/"restart.json",proof)
        assert read(p/"restart.json")==proof
    print(a,i,k,restart,[tuple(b[m]["decks"] for m in edit.KINDS)
            for b in packet["pairs"].values()],flush=True)


if __name__=="__main__":
    run(**args())
