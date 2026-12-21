"""REMIT. Only the learned read-enable current is different. No UI credit."""
from pathlib import Path
import argparse
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from verb_run import settings as old_settings,inputs,folder as verb,previous,BODIES,signature
from inset_exam import obtain,append,process,coverage,next_lines,MODES,ARMS,VIEWS,EVENTS,CAP,LENGTH
from insetr_fit import restore as acquire
from inset_cases import ASK,QUESTIONS,CONTINUE
from foldback_run import (noises,load,atlas,pages,observation,fingerprint)
from remit_fit import (folder as study,all_cases,settings as protocol,digest,restore,save,
                    read,forms,contacts,sheets,ascii_light,VERSIONS)
from remit_cell import Active


def folder(h,a,i):
    return h/("v2remit"+a+str(i))


def settings(h,a,i):
    z=verb(h,a,i)
    assert read(z/"settings.json")==old_settings(h,a,i)
    assert digest(z/"result.json")==read(z/"restart.json")["proof"]
    p=study(h,i)
    assert digest(p/"result.json")==read(p/"restart.json")["result"]
    return dict(seed=i,arm=a,ordinary=digest(z/"result.json"),fit=digest(p/"result.json"),
          versions=list(VERSIONS),parent="mixed",method="insulated",length=LENGTH,cap=CAP,
          code={f:digest(Path(__file__).with_name(f+".py")) for f in
                ("remit_exam","remit_cell","remit_fit","inset_exam","inset_measure","verb_run")})


def exposure(h,observed,drafts,old,port):
    lens=load(h/"v2keywaylens","lines")[0]["light"]
    bank=atlas(h)[0]
    views={"own":observed,"other":[],"blank":[]}
    for source in (*VIEWS,"blank"):
        for j,page in enumerate(pages(drafts,source)):
            check=next(x for x in old["lights"] if x["j"]==j and x["source"]==source)
            y=observation(lens,bank,j,page)
            assert check["valid"]==int(y is not None)
            if y is None:
                y=np.empty(0,dtype=np.int16)
            assert len(port.encode(y))==check["pieces"]
            if source=="own":
                assert np.array_equal(y,observed[j])
            else:
                views[source].append(y)
    return views


def charges(writer,views):
    field=writer.field
    pin=writer.pins
    probes=[]
    ordinary=[]
    check=forms()+[("owner",0,"requested",QUESTIONS[3]),("printed",0,"person",ASK[1]),
             ("start",0,"first",ASK[0]),("continue",0,"line",CONTINUE)]
    for source,docs in views.items():
        bank=field.deposit(*sheets([pin.encode(x) for x in docs]))
        for k,(role,idx,verb,query) in enumerate(check):
            if k<36 and source!="own":
                continue
            cue=sheets([pin.encode(ascii_light(query))]*12)
            initial=field.attend(bank,cue.x)
            selector=writer.control(contacts(cue))
            info=initial._replace(enable=selector)
            _,mixture=field.currents(info)
            assert selector.eq(selector[0]).all()
            want=int(source!="blank" and role in ("page","printed","start","continue"))
            for j,x in enumerate(mixture[:,0]):
                on=int(x>0.)
                assert not on or (selector[j]>0. and source!="blank")
                rec=dict(view=source,role=role,form=idx,verb=verb,j=j,level=float(info.level[j]),
                         gate=float(selector[j]),mass=float(x),active=on,want=want,right=int(on==want))
                (probes if k<36 else ordinary).append(rec)
    return dict(evidence=probes,regular=ordinary)


def grouped(data):
    assert len(data["evidence"])==432 and len(data["regular"])==144
    issued=[]
    for role in ("object","person","page"):
        for verb in ("Name","Give","List"):
            z=[u for u in data["evidence"] if u["role"]==role and u["verb"]==verb and u["form"]]
            assert len(z)==36
            issued.append(dict(role=role,verb=verb,n=len(z),right=sum(x["right"] for x in z),
               active=sum(x["active"] for x in z),wanted=sum(x["want"] for x in z)))
    return issued


def reference(p,read):
    texts={}
    stories={}
    qs=read(p/"questions.json")
    ns=read(p/"result.json")
    for key,receipt in qs["questions"].items():
        assert digest(p/(key+".json"))==receipt
        assert digest(p/(key+".private"))==read(p/(key+".json"))["words"]
        texts[key]=read(p/(key+".private"))
    for key,receipt in ns["continuation"].items():
        path=p/("next_"+key+".json")
        assert digest(path)==receipt and digest(path.with_suffix(".private"))==read(path)["words"]
        stories[key]=read(path.with_suffix(".private"))
    assert len(texts)==16 and len(stories)==6
    return texts,stories,qs,ns


def score(drafts,prior,ref,z,new,more):
    # Reuse the precommitted grader with untouched INSETR swapped and live baselines.
    # Only report the new insulated rows. No invented results for the live path.
    texts,stories,qs,ns=ref
    observed=coverage(drafts,{**texts,**new},prior["rows"])
    detailed={}
    for key,records in observed.items():
        unmodified=lambda x:x["mode"]!="insulated" or x["version"]!="real"
        assert [x for x in records if unmodified(x)]==[x for x in qs[key] if unmodified(x)]
        detailed[key]=[x for x in records if not unmodified(x)]
    assert more["real_blank"]==stories["real_blank"]==stories["swapped_blank"]
    for key,records in next_lines({**stories,**more},prior["rows"]).items():
        assert [x for x in records if x["version"]=="swapped"]==[x for x in ns[key] if x["version"]=="swapped"]
        detailed[key]=[x for x in records if x["version"]=="real"]
    prev=next(x for x in qs["verdict"] if x["version"]=="real" and x["mode"]=="insulated")
    verdict=detailed["verdict"][0]
    def count(rows,side,k):
        return sum(u[k] for u in rows if u["source"]==side and u.get("mode","insulated")=="insulated"
                            and u.get("version","real")=="real")
    changes={}
    for src in VIEWS:
        for k in ("update","requested","opening_a","opening_b","visible_a","visible_b"):
            changes[src+"_"+k]=count(detailed["measured"],src,k)
    delta=changes["own_update"]-count(qs["measured"],"own","update")
    low=min(x["right"] for x in grouped(z))
    useful=(changes["own_update"]>=20 and delta>=8 and verdict["spoiled"]==0 and
            verdict["name"]>=max(2,prev["name"]-1) and verdict["first"]>=prev["first"]-1)
    r=[x for x in z["regular"] if x["view"]=="own" and x["role"]=="owner"]
    assert len(r)==12
    # One question at each position in both owner histories. The always-print rule
    # would consult the page on all 24 requested-person questions.
    summary=dict(**changes,extra=delta,weakest=low,contact=int(low>=33),useful=int(useful),
                 always_wrong_source=2*len(r),owner_used=2*sum(x["active"] for x in r),
                 printed_pairs=verdict["name"],first_pairs=verdict["first"],lost=verdict["spoiled"],
                 strict=verdict["passed"],sentence=detailed["more"][0]["passed"])
    return dict(**detailed,summary=summary)


@torch.inference_mode()
def run(h,a,i,restart=False):
    setup=settings(h,a,i)
    p=folder(h,a,i)
    if not restart:
        p.mkdir(exist_ok=True)
        save(p/"settings.json",setup)
    assert read(p/"settings.json")==setup
    ident=digest(p/"settings.json")
    cfg=protocol(i,all_cases()[2])
    reader,port,pins,states,own,drafts=inputs(h,a,i)
    q=h/("v2foldbackfade"+a+str(i))
    prior=read(q/"result.json")
    views=exposure(h,own,drafts,prior,port)
    field=acquire(h,a,i,"mixed")
    ref=reference(previous(h,a,i)/"exam",read)
    complete={}
    checks={}
    for k in ("paired","same","reassigned"):
        control=restore(h,i,k,cfg)
        writer=Active(reader,port,pins,field,control)
        z=charges(writer,views)
        sub=p/k
        if not restart:
            sub.mkdir(exist_ok=True)
            save(sub/"contacts.json",dict(config=ident,**z,totals=grouped(z)))
        assert read(sub/"contacts.json")==dict(config=ident,**z,totals=grouped(z))
        decisions={}
        more={}
        receipts={}
        for event in EVENTS:
            for source in VIEWS:
                name="insulated_real_"+event+"_"+source
                old=prior["states"][event+"_direct"][0]
                def ask():
                    return obtain(writer,source,views[source],states[event],False,event,noises(i),old)
                if restart and (event,source)==("change","other"):
                    info,series=ask()
                    checks[k]=signature(series)
                    assert read(sub/(name+".private"))==series
                    assert all(read(sub/(name+".json"))[x]==s for x,s in info.items())
                decisions[name],receipts[name]=process(ident,ask,sub,name)
        for source in (*VIEWS,"blank"):
            tag="real_"+source
            def line():
                return append(writer,views[source],states["sham"],noises(i))
            if restart and k=="paired" and source=="own":
                info,series=line()
                assert read(sub/("next_"+tag+".private"))==series
                assert all(read(sub/("next_"+tag+".json"))[x]==s for x,s in info.items())
                checks["line"]=signature(series)
            more[tag],receipts["next_"+tag]=process(ident,line,sub,"next_"+tag)
        outcome=score(drafts,prior,ref,z,decisions,more)
        report=dict(config=ident,contacts=digest(sub/"contacts.json"),receipts=receipts,**outcome)
        if not restart:
            save(sub/"result.json",report)
        assert read(sub/"result.json")==report
        complete[k]=digest(sub/"result.json")
        print(a,i,k,outcome["summary"],flush=True)
    entry=dict(config=ident,links=complete)
    if not restart:
        save(p/"result.json",entry)
    assert read(p/"result.json")==entry
    if restart:
        assert len(checks)==4
        save(p/"restart.json",dict(result=digest(p/"result.json"),checks=checks))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=BODIES)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))
