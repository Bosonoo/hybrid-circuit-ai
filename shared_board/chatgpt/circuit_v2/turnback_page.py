"""TURNBACK. Learned reading request made before the manuscript becomes available."""
from pathlib import Path
import argparse
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

import remit_exam as old
from remit_exam import (read,save,digest,signature,previous,exposure,reference,score,inputs,
                        noises,acquire,BODIES,forms,fingerprint,grouped,process,
                        EVENTS,VIEWS,QUESTIONS,ASK,CONTINUE,CAP,LENGTH)
from inset_body import Writing,ROWS,TOTAL,ascii_light,sheets,decode_batch
from polarity_cell import contacts
import polarity_fit as fit
from polarity_cases import VERSIONS


def folder(h,a,i):
    return h/("v2turnback"+a+str(i))


def fits(h,i):
    p=fit.folder(h,i)
    assert read(p/"restart.json")==dict(result=digest(p/"result.json"),versions=list(VERSIONS))
    prior=read(p/"settings.json")
    assert prior==fit.config(i,fit.design(h)[-1])
    return prior


def config(h,a,i,settings):
    origin=old.folder(h,a,i)
    assert read(origin/"settings.json")==old.settings(h,a,i)
    assert read(origin/"restart.json")["result"]==digest(origin/"result.json")
    return dict(arm=a,seed=i,signed=signature(settings),earlier=digest(origin/"result.json"),
            echo=digest(origin/"restart.json"),length=LENGTH,cap=CAP,versions=list(VERSIONS),
            fit=digest(fit.folder(h,i)/"result.json"),
            code={k:digest(Path(__file__).with_name(k+".py")) for k in
              ("turnback_page","polarity_fit","polarity_cell","remit_exam","inset_body",
               "inset_exam","inset_measure","verb_run","foldback_run")})


def fetch(selector,eye):
    """All members of this batch receive the very same question."""
    assert selector.ndim==1 and selector.numel()>0
    active=selector>0
    assert bool(active.eq(active[0]).all())
    return eye() if bool(active[0]) else None


class Ask(Writing):
    def __init__(self,reader,port,pins,field,control):
        super().__init__(reader,port,pins,field)
        self.control=control

    def inspect(self,state,questions,eye):
        cue=sheets([self.pins.encode(ascii_light(q)) for q in questions])
        voltage=self.control(contacts(cue))
        gate=voltage[:,0]
        light=fetch(gate,eye)
        # Clear the old view in either condition. The live body continues.
        now=self.start(state[:-1]) if light is None else self.see(state,light,False)
        bank=now[-1][0]
        field=self.field.attend(bank.view(-1,ROWS,TOTAL),cue.x)._replace(enable=gate)
        nxt=[[1,*self.reader.tokens(q),3,2] for q in questions]
        ordinary,body=self.reader.advance(nxt,state[:-1])
        pulses=self.field.currents(field)
        logits=self.field.combine(ordinary,pulses,0)
        if light is None:
            assert torch.equal(logits,ordinary) and not bool(pulses[1].any())
        reading=bank,field.value.flatten(1),gate[:,None],field.release[:,None],field.level[:,None].gt(0.).float()
        info=dict(current=float(gate[0]),change=float(voltage[0,1]),read=int(light is not None),
            active=int((pulses[1][:,0]>0).sum()),n=len(questions),
            first=signature([float(v) for v in ordinary.max(-1).values]))
        return (logits,body+(reading,)),info

    def speak(self,state,q,eye,rng,cap):
        request,detail=self.inspect(state,[q]*12,eye)
        text,tail=decode_batch(self,request,self.port.mask,rng,cap,True)
        return text,tail,detail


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
            selector=writer.control(contacts(cue))[:,0]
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


def exam(w,doc,state,rng,ref,extended=False):
    start=w.start(state)
    assert fingerprint(state)==ref
    views=[]
    def available():
        views.append(1)
        return doc
    calls=[]
    answers={}
    def ask(key,q,prior,limit):
        before=fingerprint(prior)
        answer,after,info=w.speak(prior,q,available,rng,limit)
        assert fingerprint(prior)==before
        calls.append(dict(test=key,start=before,end=fingerprint(after),**info))
        answers[key]=answer
        return after
    if extended:
        ask("continue",CONTINUE,start,LENGTH)
    else:
        prior=ask("object",QUESTIONS[2],start,CAP)
        ask("requested",QUESTIONS[3],prior,CAP)
        ask("first",ASK[0],start,CAP)
        ask("visible",ASK[1],start,CAP)
        answers["name"]=answers.pop("requested")
        answers["prop"]=answers.pop("object")
    assert fingerprint(state)==ref and len(views)==sum(x["read"] for x in calls)
    return dict(decisions=calls,contact=ref),answers["continue"] if extended else answers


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
