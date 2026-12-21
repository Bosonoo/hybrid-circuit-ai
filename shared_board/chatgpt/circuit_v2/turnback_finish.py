"""Complete TURNBACK. Adapt only the key order required by the FOLDBACK assessor.

Keep turnback_page.py pinned because the short and long runs use its hash.
"""
from pathlib import Path
import argparse
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from turnback_page import (folder,config,fits,fit,save,read,signature,digest,inputs,exposure,
    reference,acquire,previous,Ask,charges,grouped,exam,process,noises,VERSIONS,BODIES,
    EVENTS,VIEWS,score as grade)
from foldback_cases import LABELS


def align(replies):
    assert set(replies)==set(LABELS)
    return {key:replies[key] for key in LABELS}


def score(drafts,prior,ref,contacts,answers,more):
    arranged={key:align(z) for key,z in answers.items()}
    assert arranged==answers
    return grade(drafts,prior,ref,contacts,arranged,more)


@torch.inference_mode()
def run(h,a,i,restart=False):
    fieldcfg=fits(h,i)
    setup=config(h,a,i,fieldcfg)
    p=folder(h,a,i)
    if not restart:
        p.mkdir(exist_ok=True)
        save(p/"settings.json",setup)
    assert read(p/"settings.json")==setup
    ident=digest(p/"settings.json")
    save(p/"order.json",dict(config=ident,labels=list(LABELS),adapter=digest(Path(__file__))))
    reader,port,pins,states,own,drafts=inputs(h,a,i)
    q=h/("v2foldbackfade"+a+str(i))
    prior=read(q/"result.json")
    views=exposure(h,own,drafts,prior,port)
    field=acquire(h,a,i,"mixed")
    ref=reference(previous(h,a,i)/"exam",read)
    complete={}
    checks={}
    for k in VERSIONS:
        control=fit.restore(h,i,k,fieldcfg)
        writer=Ask(reader,port,pins,field,control)
        z=charges(writer,views)
        sub=p/k
        if not restart:
            sub.mkdir(exist_ok=True)
            save(sub/"contacts.json",dict(config=ident,**z,totals=grouped(z)))
        assert read(sub/"contacts.json")==dict(config=ident,**z,totals=grouped(z))
        decisions={}
        more={}
        receipts={}
        seen={}
        def obtain(event,source,extended):
            name=("next_real_"+source if extended else "insulated_real_"+event+"_"+source)
            def ask():
                return exam(writer,views[source],states[event],noises(i),
                            prior["states"][event+"_direct"][0],extended)
            if restart and ((not extended and (event,source)==("change","other")) or
                    (extended and k=="ordered" and source=="own")):
                info,series=ask()
                checks[k+str(int(extended))]=signature(series)
                assert series==read(sub/(name+".private"))
                assert all(read(sub/(name+".json"))[x]==y for x,y in info.items())
            result,receipts[name]=process(ident,ask,sub,name)
            detail=read(sub/(name+".json"))
            for x in detail["decisions"]:
                assert x["read"]==int(x["current"]>0.) and x["active"]<=12*x["read"]
                assert seen.setdefault(x["test"],x["current"])==x["current"]
            return result
        for event in EVENTS:
            for source in VIEWS:
                decisions["insulated_real_"+event+"_"+source]=obtain(event,source,False)
        for source in (*VIEWS,"blank"):
            more["real_"+source]=obtain("sham",source,True)
        assert len(seen)==5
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
        assert len(checks)==len(VERSIONS)+1
        save(p/"restart.json",dict(result=digest(p/"result.json"),checks=checks))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=BODIES)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))
