"""VERB. Only examiner copies see altered electrical permission. Fixed optical readings, no OS."""
import sys
from pathlib import Path
import argparse
import torch
import numpy as np
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import insetr_exam as former
from insetr_fit import (folder as previous,read,restore,store,prepared,signature,digest,
          BODIES,Pins,Writing,CONDITIONS,sheets,ascii_light,config,seals)
from inset_cell import ROWS,TOTAL
from foldback_run import (recover,pages,load,atlas,observation,fingerprint,CAP,noises,decode_batch)
from foldback_cases import scenes,token,opening
from verb_cases import VERBS,GROUPS,forms,seal,TRIALS,EVENTS
from verb_measure import conclusions

LOCK="dbd044907f12aedb993f8a8192407f8195543814e92985c28e8723f02f508551"


def folder(h,a,i):
    return h/("v2verb"+a+str(i))


def settings(h,a,i):
    assert seal()==LOCK
    q=h/("v2foldbackfade"+a+str(i))
    ref=read(q/"result.json")
    assert digest(q/"replies.private")==ref["sha256"]
    assert digest(q/"paused.pt")==read(q/"pause.json")["sha256"]
    assert digest(q/"pause.json")==ref["snapshot"]
    assert digest(q/"result.json")==read(q/"restart.json")["result"]
    p=previous(h,a,i)/"exam"
    assert read(p/"settings.json")==former.settings(h,a,i)
    assert read(p/"result.json")["questions"]==digest(p/"questions.json")
    return dict(arm=a,seed=i,revision=digest(p/"result.json"),early=digest(q/"restart.json"),
          engine=str(torch.__version__),fixed=LOCK,cap=CAP,starts=ref["snapshot"],
          code={k:digest(Path(__file__).with_name(k+".py")) for k in
          ("verb_run","verb_cases","verb_measure","insetr_exam","inset_body",
           "inset_cell","insetr_fit","foldback_cases","refrain_run")})


def inputs(root,a,i):
    reader,port,source=prepared(root,a,i,"fade")
    cfg=read(previous(root,a,i)/"settings.json")
    assert cfg==config(root,a,i,source,seals())
    pin=Pins(reader.net.embedding.weight,port)
    q=root/("v2foldbackfade"+a+str(i))
    weights,lens=load(root/"v2keywaylens","lines")
    bank,stamp=atlas(root)
    drafts,basis=recover(root,a,i,"fade",source,lens["weights"],stamp)
    assert read(q/"settings.json")==basis
    states=torch.load(q/"paused.pt",map_location="cpu",weights_only=True)
    assert read(q/"pause.json")["starts"]=={k:fingerprint(v) for k,v in states.items()}
    observed=[]
    for j,text in enumerate(pages(drafts,"own")):
        result=observation(weights["light"],bank,j,text)
        if result is None:
            result=np.empty(0,dtype=np.int16)
        observed.append(result)
    return reader,port,pin,states,observed,drafts


def charges(net,pin,docs,kind):
    bank=net.deposit(*sheets([pin.encode(x) for x in docs]))
    samples={}
    measures=[]
    for group,k,v,q in forms():
        lights=pin.encode(ascii_light(q))
        cue=sheets([lights]*12).x
        signal=net.attend(bank,cue)
        _,mix=net.currents(signal)
        for j in range(12):
            measures.append(dict(policy=kind,group=group,form=k,verb=v,j=j,
                       vote=float(signal.enable[j]),release=float(signal.release[j]),
                       mass=float(signal.level[j]),mix=float(mix[j,0]),active=int(mix[j,0]>0)))
        if group=="object" and k==0:
            samples[v]=(q,signal)
    return measures,samples,bank


def route(writer,state,fields,verb,donor,rng):
    q,stim=fields[verb]
    enable=fields[donor][1].enable if donor!="off" else torch.zeros_like(stim.enable)
    use=stim._replace(enable=enable)
    assert torch.equal(use.value,stim.value) and torch.equal(use.level,stim.level)
    bank=state[-1][0]
    req=[1,*writer.reader.tokens(q),3,2]
    ordinary,body=writer.reader.advance([req]*12,state[:-1])
    current=writer.field.currents(use)
    first=writer.field.combine(ordinary,current,0)
    code=bank,use.value.flatten(1),enable[:,None],use.release[:,None],use.level[:,None].gt(0.).float()
    after=body+(code,)
    if verb==donor:
        base,control=writer.query(state,[q]*12)
        assert torch.equal(base,first) and fingerprint(after)==fingerprint(control)
    if donor=="off":
        assert torch.equal(ordinary,first)
    ans,tail=decode_batch(writer,(first,after),writer.port.mask,rng,CAP,True)
    return ans,current[1][:,0],tail


def matches(path,series,event):
    tag="insulated_real_"+event+"_own"
    p=path/(tag+".json")
    assert digest(p)==read(path/"questions.json")["questions"][tag]
    assert read(p)["words"]==digest(p.with_suffix(".private"))
    assert series==read(p.with_suffix(".private"))["prop"]


def branches(writer,initial,stim,bank,event,docs,drafts,rng,direct,prev):
    s=writer.see(writer.start(initial),docs,False)
    assert torch.equal(bank,s[-1][0].view(-1,ROWS,TOTAL))
    start=fingerprint(s)
    answers=[]
    audit={}
    for v,d in TRIALS:
        series,mixture,tail=route(writer,s,stim,v,d,rng)
        if v==d=="Name":
            matches(prev,series,event)
        if v=="Name" and d=="off":
            assert series==direct[event+"_direct"]["prop"]
        assert fingerprint(s)==start
        proof=fingerprint(tail)
        audit[v+"_"+d]=dict(begin=start,after=proof,words=signature(series))
        for j,(r,case) in enumerate(zip(series,scenes(),strict=True)):
            prop=case["alt" if event=="change" else "obj"]
            _,seen=opening(pages(drafts,"own")[j])
            active=int(mixture[j]>0)
            person=token(r,case["name"])
            target=int(person and case["name"].lower() in seen)
            got=token(r,prop)
            goal=writer.pins.lexeme(ascii_light(prop))
            beginning=int(bool(r["ids"] and r["ids"][0]==goal[0]))
            answers.append(dict(event=event,verb=v,gate=d,j=j,active=active,mix=float(mixture[j]),
                  object=got,printed=target,ended=int(r["reason"]=="end"),first=beginning,
                  person=person,requested=token(r,case["obj"]),alternate=token(r,case["alt"]),
                  blocked=r["blocked"],reply=signature([r["text"],r["reason"]]),length=len(r["ids"])))
    return answers,audit


@torch.inference_mode()
def run(h,a,i,restart=False):
    now=time.monotonic()
    cfg=settings(h,a,i)
    dest=folder(h,a,i)
    if not restart:
        dest.mkdir(exist_ok=True)
        store(dest/"settings.json",cfg)
    assert read(dest/"settings.json")==cfg
    reader,port,pin,states,observed,drafts=inputs(h,a,i)
    actual=read(h/("v2foldbackfade"+a+str(i))/"replies.private")
    pre=previous(h,a,i)/"exam"
    rows=[]
    answers=[]
    audit={}
    path=dest/"result.json"
    if restart:
        prior=read(path)
        assert prior["config"]==digest(dest/"settings.json")
    for method in CONDITIONS:
        net=restore(h,a,i,method)
        obs,stim,sheet=charges(net,pin,observed,method)
        rows.extend(obs)
        if method!="mixed":
            continue
        writer=Writing(reader,port,pin,net)
        for event in EVENTS[:1] if restart else EVENTS:
            data,sign=branches(writer,states[event],stim,sheet,event,observed,drafts,noises(i),actual,pre)
            print(a,i,event,len(data),flush=True)
            answers.extend(data)
            audit[event]=sign
    if restart:
        assert rows==prior["rows"] and audit["change"]==prior["proof"]["change"]
        assert answers==[r for r in prior["answers"] if r["event"]=="change"]
        assert prior["summary"]==conclusions(rows,prior["answers"])
        store(dest/"restart.json",dict(cases=len(answers),probes=len(rows),proof=digest(path)))
        return
    summary=conclusions(rows,answers)
    doc=dict(config=digest(dest/"settings.json"),rows=rows,answers=answers,proof=audit,summary=summary)
    if not path.exists():
        store(path,dict(seconds=time.monotonic()-now,**doc))
    previous_doc=read(path)
    assert previous_doc.pop("seconds")>0 and previous_doc==doc
    print(summary["verdict"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=BODIES)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))
