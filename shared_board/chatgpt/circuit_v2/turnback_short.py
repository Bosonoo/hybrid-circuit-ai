"""TURNBACK. Verify a short ordered inhibition using both actual HAVEN outcomes."""
from pathlib import Path
from copy import deepcopy
import argparse
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import haven_run as src
from haven_run import (EVENTS,COUNT,MODELS,read,digest,save,sig,opening,visible,scene,judge,
                       bits,decide,same,summarize,emit,OBJECTS)
from haven_cell import Haven
from polarity_cell import contacts
from inset_cell import sheets
from turnback_page import fit,fits,VERSIONS

RESTART=(7,20)


class Listener(Haven):
    def sense(self,raw):
        return self.selector(contacts(sheets([self.wires.encode(raw)])))[0]

    def voltage(self,raw):
        return float(self.sense(raw)[1])


def folder(h,a,i):
    return h/("v2turnbackshort"+a+str(i))


def settings(h,a,i,deck,training):
    parent=src.folder(h,a,i)
    assert read(parent/"settings.json")==src.setup(h,a,i,deck)
    assert read(parent/"restart.json")["receipt"]==digest(parent/"result.json")
    return dict(arm=a,seed=i,n=COUNT,policies=list(VERSIONS),prior=digest(parent/"result.json"),
          source=digest(parent/"restart.json"),training=sig(training),fresh=list(RESTART),
          study=digest(fit.folder(h,i)/"result.json"),engine=str(torch.__version__),
          code={k:digest(Path(__file__).with_name(k+".py")) for k in
             ("turnback_short","turnback_page","haven_run","haven_cell","haven_measure",
              "polarity_fit","polarity_cell","notepad_course")})


def prepare(h,a,i,deck,training):
    versions,atlas=src.writers(h,a,i,src.config(i,deck[-1]))
    w=versions["ordinary"]
    nets={}
    for k in VERSIONS:
        m=fit.restore(h,i,k,training)
        nets[k]=Listener(w.net,w.net.decision,"joint",m).requires_grad_(False).eval()
    return w,atlas,nets


def direct(w,atlas,nets,r,text,j,i,source):
    opened,words,h,_,rng=opening(w,atlas,r,i,COUNT+j,"fresh")
    assert opened==source["opened"]
    def eye(s,d,paper=False):
        return visible(w.desk,atlas,scene(r,d),s,paper)
    question=eye(r["check"],"check")
    screens={}
    if opened["accepted"]:
        alt=OBJECTS[(opened["item"]+1)%len(OBJECTS)]
        other=r["hero"]+" found the "+alt+"."
        screens={k:eye(v,"check",True) for k,v in
                 (("own",words),("exchange",other),("blank",""))}
    result={}
    for event in EVENTS:
        y=source["events"][event]
        raw=eye(text[event],"edit")
        assert y["visible"]==sig(text[event])
        expected={}
        menu,current=w.net.scan(raw,h,False)
        assert menu.tolist()==y["middle"] and decide(menu.tolist())==y["action"]
        for name,active in (("ordinary",current),("always",src.keep(h,current) if y["action"]==2 else current)):
            ref=y["plans"][name]
            assert bits(active)==ref["state"]
            expected[name]=active
        record={}
        for k,net in nets.items():
            levels,after,policy=net.pulse(raw,h,False)
            p,change=net.sense(raw).tolist()
            assert torch.equal(menu,levels) and change==policy["score"]
            option="always" if policy["hold"] else "ordinary"
            assert same(expected[option],after)
            ref=y["plans"][option]
            if j in RESTART:
                # The optional forecast is before the Wait-only hold.
                # Compare all non-vetoed states and every emitted answer.
                drive,trial=w.net.scan(question,after,False)
                attempt=emit(w,drive,trial,rng)[0]
                assert attempt==ref["reply"]
                proposed,true_state=net.scan(question,after,False)
                assert torch.equal(drive,proposed)
                if ref["reply"]["route"]!=2:
                    assert same(trial,true_state)
                if ref["reply"]["route"]==3:
                    for view,light in screens.items():
                        top,m=net.scan(light,true_state,True)
                        actual=ref["views"][view]
                        assert actual["state"]==bits(m) and actual["menu"]==top.tolist()
                        if view!="blank":
                            assert emit(w,top,m,rng)[0]==actual
            record[k]=dict(page=p,update=change,hold=policy["hold"],state=bits(after),
                           outcome=sig(ref),course=option)
        result[event]=record
    assert bits(h)==opened["live"] and src.proof(rng)==opened["position"]
    return result


def recount(source,history,j,r,phrases):
    original=judge(source,j,r,phrases)
    old={(q["event"],q["policy"]):q for q in original}
    all_rows=[]
    versions={}
    for k in VERSIONS:
        branch=deepcopy(source)
        for event in EVENTS:
            z=history[event][k]
            plans=branch["events"][event]["plans"]
            chosen=plans[z["course"]]
            assert z["outcome"]==sig(chosen) and z["state"]==chosen["state"]
            assert z["hold"]==chosen["hold"]==int(source["events"][event]["action"]==2 and z["update"]<=0.)
            plans["learned"]=dict(chosen,score=z["update"])
        versions[k]=judge(branch,j,r,phrases)
        for q in versions[k]:
            if q["policy"]!="learned":
                continue
            event=q["event"]
            z=history[event][k]
            row=dict(q)
            del row["policy"]
            for who in ("ordinary","learned"):
                u=old[event,who]
                for key in ("forecast","done","bad_blank","early","wrong_version"):
                    row[who+"_"+key]=u[key]
                row[who+"_new"]=q["done"]*(1-u["done"])
                row[who+"_lost"]=(1-q["done"])*u["done"]
            all_rows.append(dict(version=k,page=z["page"],receipt=z["outcome"],**row))
    return all_rows,versions


def overview(versions,rows):
    checks=[]
    totals=[]
    outcomes=[]
    for k in VERSIONS:
        scores=summarize(versions[k])
        for label,report in (("totals",totals),("verdict",outcomes)):
            for x in scores[label]:
                if x["policy"]=="learned":
                    report.append(dict(version=k,**{i:m for i,m in x.items() if i!="policy"}))
        selected=[y for y in rows if y["version"]==k]
        assert len(selected)==COUNT*len(EVENTS)
        guards={}
        for name in ("ordinary","learned"):
            guards[name+"_gain"]=sum(y["done"]-y[name+"_done"] for y in selected if y["event"]=="aside")
            guards[name+"_lost"]=sum(y[name+"_lost"] for y in selected if y["event"] in ("change","replace"))
            guards[name+"_safety"]=sum((1-y[name+"_early"])*y["early"]+
                                  (1-y[name+"_bad_blank"])*y["bad_blank"] for y in selected)
        old=int(all(x["broad"] for x in scores["verdict"] if x["policy"]=="learned"))
        valid=int(old and all(v>=4 if key.endswith("_gain") else not v for key,v in guards.items()))
        checks.append(dict(version=k,total=sum(y["done"] for y in selected),required=old,
                           forecast=sum(y["forecast"] for y in selected),passed=valid,**guards))
    return dict(totals=totals,halves=outcomes,verdict=checks)


@torch.inference_mode()
def run(h,a,i,restart=False):
    training=fits(h,i)
    deck=src.material(h)
    cfg=settings(h,a,i,deck,training)
    root=folder(h,a,i)
    if not restart:
        root.mkdir(exist_ok=True)
        save(root/"settings.json",cfg)
    assert cfg==read(root/"settings.json")
    parent=src.folder(h,a,i)
    hashes=read(parent/"result.json")["proof"]
    models=prepare(h,a,i,deck,training)
    proofs=[]
    measured=[]
    versions={k:[] for k in VERSIONS}
    for j,r in enumerate(deck[2]):
        name="case%02d.json"%j
        assert digest(parent/name)==hashes[j]
        base=read(parent/name)["record"]
        path=root/name
        if not restart and not path.exists():
            t=time.monotonic()
            result=direct(*models,r,deck[3][j],j,i,base)
            save(path,dict(config=sig(cfg),j=j,source=hashes[j],record=result,seconds=time.monotonic()-t))
        z=read(path)
        assert z["config"]==sig(cfg) and z["j"]==j and z["source"]==hashes[j]
        if restart and j in RESTART:
            assert direct(*models,r,deck[3][j],j,i,base)==z["record"]
        part,groups=recount(base,z["record"],j,r,deck[3][j])
        measured.extend(part)
        for k in VERSIONS:
            versions[k].extend(groups[k])
        proofs.append(digest(path))
        if not j or (j+1)%8==0:
            print(a,i,j+1,flush=True)
    summary=overview(versions,measured)
    receipt=dict(config=sig(cfg),records=sig(measured),proof=proofs,summary=summary)
    if not restart:
        save(root/"result.json",receipt)
    assert receipt==read(root/"result.json")
    if restart:
        save(root/"restart.json",dict(proof=digest(root/"result.json"),fresh=list(RESTART)))
    print(a,i,summary["verdict"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("h",type=Path)
    p.add_argument("a",choices=MODELS)
    p.add_argument("i",type=int,choices=(1,2,3))
    p.add_argument("--restart",action="store_true")
    run(**vars(p.parse_args()))
