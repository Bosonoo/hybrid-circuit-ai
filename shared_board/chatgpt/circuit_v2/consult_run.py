"""CONSULT. Let the writer choose to look, then test the actual claim on RGB."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from consult_fit import (MODELS,METHODS,SEAL,folder,prepare,deploy,save,read,digest,sig)
from consult_cases import PANELS
from consult_cell import mixed,currents,STEPS
from lookback_run import (folder as archive,restore,confidence,first,visible,scene,segment,record,
                  THRESHOLD,fingerprint,EMPTIES,replay,Reading,line)
from lookback_scores import quiet

VIEWS=("names","familiar")


def sources():
    return {s:digest(Path(__file__).with_name(s+".py")) for s in
       ("consult_run","consult_fit","consult_cell","consult_cases","lookback_run",
        "lookback_scores","afterimage_cell","notepad_desk","bookplate_world")}


def verified(root,arm,i,method):
    here,device,bank,settings,_,names,familiar=prepare(root,arm,i)
    actor,result=deploy(device,here,settings,method)
    past=archive(root,arm,i)
    mark=read(past/"written.json")
    assert mark["cfg"]==settings["past"]
    fit=read(here/"trained.json")
    assert fit["params"]==sig(settings) and fit["fits"][method]==sig(result)
    setup=dict(seed=i,arm=arm,method=method,parent=sig(settings),study=SEAL,
               frozen=result["weights"],training=digest(here/"trained.json"),
               earlier=digest(past/"written.json"),threshold=THRESHOLD,code=sources())
    out=here/method/"desk"
    out.mkdir(exist_ok=True)
    save(out/"settings.json",setup)
    return out,past,actor,bank,setup,dict(names=names,familiar=familiar)


def choice(level):
    return int(level.argmax()) if float(level.max())>=THRESHOLD else 2


def perturb(start,partner,mode):
    a,xy=start
    h=mixed(a.language,mode,None if partner is None else partner[0].language)
    return a._replace(language=h),xy


def requested(actor,bank,case,prior,word,other):
    # Two examiner-only conditions using the same rendered owner question.
    # There is no stimulus or teacher pointing to a correct destination.
    x=first(actor,bank,case,prior,word,"check")
    twin=first(actor,bank,case,prior,other,"check")
    assert x.first==twin.first and torch.equal(x.light,twin.light)
    assert fingerprint(x.page)==fingerprint(twin.page)
    basic=dict(choice=x.first,route=x.light.tolist(),check=fingerprint(x.page))
    if x.first<0:
        return basic,None
    start=prior[0]
    image=Reading(bank,scene(case,"check"),case["check"],word,cursor=prior[1]).frame()
    raw=line(actor.w,image,68)
    old,_,previous,current=currents(actor.net,raw,start.language,False)
    data=current if actor.net.mode=="return" else previous
    assert torch.equal(actor.net.link(data,old)[0].softmax(-1),x.light)
    h=x.page.language
    own=confidence(actor,h,case["origin"])
    r=dict(**basic,direct=own,old=old[0].softmax(-1).tolist(),
           signal=float(data[0,-STEPS:].mean()),pages={})
    for label,text in zip(EMPTIES,(word,other,""),strict=True):
        try:
            scene0=scene(case,"check")
            display=visible(actor,bank,scene0,text,True)
            level,z=actor.net.scan(display,h,True)
        except ValueError as e:
            if str(e)!="unsupported word count":
                raise
            continue
        answer=confidence(actor,z,case["origin"])
        r["pages"][label]=dict(**answer,route=choice(level),matches=int(
                      answer["stop"] and sig(text)==answer["answer"]))
    return r,(old,data)


def exchanged(net,earlier,other):
    if earlier is None or other is None:
        return dict(swap=-1)
    old,values=earlier
    target=values.clone()
    target[:,-STEPS:]=other[1][:,-STEPS:]
    v=net.link(target,old)[0].softmax(-1)
    return dict(swap=choice(v),substitute=v.tolist())


def timing(entries,phase,actor,bank,case,previous,text,other):
    # Hidden examiner variants do not alter the first image or answerer.
    segment(entries,actor,bank,case,phase,"check",replay(previous),text)
    if entries[phase][0]["page_calls"]:
        for tag,paper in (("twin",other),("empty","")):
            segment(entries,actor,bank,case,phase+"_"+tag,"check",replay(previous),paper)


def name_visit(records,actor,bank,case,at,partner,word,other):
    r=dict(case,check=case["query"])
    evidence={}
    fields={}
    conditions={"normal":at,"erased":perturb(at,None,"erased")}
    if partner is not None:
        conditions["half"]=perturb(at,partner,"half")
    interrupt,_=segment(records,actor,bank,dict(case,edit=case["distraction"]),
        "interruption","edit",replay(at),word)
    if interrupt and quiet(records["interruption"][0]):
        conditions["interrupt"]=interrupt
    for k in PANELS:
        if k not in conditions:
            continue
        current=conditions[k]
        h=fingerprint(current[0])
        test,fields[k]=requested(actor,bank,r,current,word,other)
        timing(records,k,actor,bank,r,current,word,other)
        assert h==fingerprint(current[0])
        actual=records[k][0]
        assert actual["initial"]==test["route"] and actual["first"]==test["choice"]
        evidence[k]=test
    for src,dst in (("normal","erased"),("erased","normal")):
        evidence[src].update(exchanged(actor.net,fields[src],fields[dst]))
    return evidence


def history(entries,actor,bank,row):
    page,word=None,""
    for k in ("intro","write"):
        page,word=segment(entries,actor,bank,row,k,k,page,word)
        if page is None:
            break
    return page,word


def matched(now,previous):
    # The new levels can change, so compare actual movement and all reached
    # continuous state rather than the menu probability vector.
    fields=("moved","end","review","output","ticks","page_calls")
    return set(now)==set(previous) and all(
        now[k][0][f]==previous[k][f] for k in now for f in fields)


def visit(out,past,actor,bank,cfg,stage,case):
    j=case["index"]
    dest=out/stage
    stem="visit%02d"%j
    target=dest/(stem+".json")
    if target.exists():
        assert read(target)["cfg"]==sig(cfg)
        return digest(target)
    start=time.monotonic()
    entries={}
    new,ink=history(entries,actor,bank,case)
    checkpoint,word=restore(past,stage,j)
    prior=read(past/stage/("write%02d.json"%j))
    same=matched(entries,prior["entries"])
    new_saved=int(new is not None and entries["write"][0]["opened"]==0 and
                  entries["write"][0]["submitted"] and quiet(entries["intro"][0]) and ink==case["origin"])
    evidence={}
    if checkpoint is not None:
        if same:
            assert ink==word and new is not None
            assert fingerprint(new[0])==fingerprint(checkpoint[0]) and new[1]==checkpoint[1]
        # In a mismatch retain the matched-decision comparison from the old
        # writer's snapshot. The entire visit then cannot earn a pass.
        current=new if same else checkpoint
        sign=fingerprint(current[0])
        for flag in ("quiet","read"):
            segment(entries,actor,bank,case,flag,flag,replay(current),word)
        if stage=="names":
            partner,adjacent=restore(past,stage,j^1)
            evidence=name_visit(entries,actor,bank,case,current,partner,word,adjacent)
        else:
            edited,_=segment(entries,actor,bank,case,"edit","edit",replay(current),word)
            if edited and quiet(entries["edit"][0]):
                segment(entries,actor,bank,case,"check","check",edited,word)
        assert sign==fingerprint(current[0])
    info=record(dest,stem,entries)
    save(target,dict(**info,config=cfg["parent"],cfg=sig(cfg),stage=stage,j=j,seconds=time.monotonic()-start,
                evidence=evidence,source=sig(word),eligible=prior["eligible"],saved=prior["accurate"],
                prefix=int(same),full=new_saved,earlier=digest(past/stage/("write%02d.json"%j))))
    return digest(target)


def run(root,arm,i,method):
    out,prior,actor,bank,cfg,samples=verified(root,arm,i,method)
    receipts={}
    for stage in VIEWS:
        (out/stage).mkdir(exist_ok=True)
        for d in samples[stage]:
            receipts[stage+str(d["index"])]=visit(out,prior,actor,bank,cfg,stage,d)
        print(arm,i,method,stage,len(receipts),flush=True)
    save(out/"result.json",dict(settings=sig(cfg),proof=receipts))


def check(root,arm,i,method):
    out,prior,actor,bank,cfg,samples=verified(root,arm,i,method)
    mark=read(out/"result.json")
    assert mark["settings"]==sig(cfg)
    receipt={}
    for stage in VIEWS:
        for record0 in samples[stage]:
            j=record0["index"]
            file=out/stage/("visit%02d.json"%j)
            assert digest(file)==mark["proof"][stage+str(j)]
            report=read(file)
            old,word=restore(prior,stage,j)
            if old is None:
                continue
            for role in ("quiet","read"):
                v=first(actor,bank,record0,old,word,role)
                assert v.light.tolist()==report["entries"][role]["initial"]
            if stage=="names":
                doc=dict(record0,check=record0["query"])
                tests={"normal":old,"erased":perturb(old,None,"erased")}
                mate,other=restore(prior,stage,j^1)
                if mate:
                    tests["half"]=perturb(old,mate,"half")
                for k,w in tests.items():
                    snap=first(actor,bank,doc,w,word,"check")
                    assert snap.first==report["evidence"][k]["choice"]
                    assert fingerprint(snap.page)==report["evidence"][k]["check"]
                    assert snap.light.tolist()==report["entries"][k]["initial"]
            receipt[stage+str(j)]=digest(file)
    save(out/"restart.json",dict(result=digest(out/"result.json"),count=len(receipt),proof=sig(receipt)))
    print(method,"restored",len(receipt),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("method",choices=METHODS)
    cli.add_argument("operation",choices=("live","check"))
    a=cli.parse_args()
    with torch.inference_mode():
        (run if a.operation=="live" else check)(a.root,a.arm,a.seed,a.method)
