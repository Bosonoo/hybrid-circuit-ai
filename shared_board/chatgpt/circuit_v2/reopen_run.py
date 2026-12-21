"""Reconstruct an actual published draft's language path. Read externally positioned pages."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import sys
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reopen_cases import QUESTIONS,VIEWS,papers,deck,assess,digest_text
from tailpiece_run import (initialize,respond,choose,pack_private,inspect,where,folder,
                 spec,setup,save,restore,digest,signature,ask,LIMIT,replay,state_distance,codes)
from tailpress_run import (settings as parent_settings,Writer,place as parent,FAMILIES,COURSES)
from bookplate_world import Reading
from bookplate_cell import read_page
from quarto_cases import layout

LOCK="e95f5104d925d28d8865403e362cab0d19f69e955181b518ba484b494c1e12c3"
ORDER=(2,0,3,1)


def directory(root,f,i,c):
    return root/("v2reopen"+c+f+str(i))


def load(p):
    return json.loads(p.read_bytes())


def files():
    return {s:digest(Path(__file__).with_name(s+".py")) for s in
     ("reopen_cases","reopen_run","bookplate_cell","bookplate_world","bookplate_cases",
       "tailpiece_run","tailpress_run","keyway_cell","quarto_cases","ligature_cell","ligaturer_cell")}


def prepare(root,f,i,c):
    cases,receipt=deck()
    assert receipt==LOCK
    (reader,port),actor,bank,proof=restore(root,f,i,c,"live")
    prior=folder(root,f,i,c,"live")
    base=setup(root,f,i,c,"live",proof)
    assert base==load(prior/"settings.json")
    direct=where(root,f,i,c)
    info=load(direct/"settings.json")
    assert info==spec(base,prior,load(root/"v2tailpieceaudit/result.json"))
    old=parent(root,f,i,c)
    source=load(old/"settings.json")
    assert source==parent_settings(base,info)
    assert load(old/"result.json")["settings"]==signature(source)
    reader.net=Writer(reader.net,reader.codec).eval().requires_grad_(False)
    choose(reader.net,"select")
    out=directory(root,f,i,c)
    config=dict(family=f,seed=i,course=c,receipt=receipt,base=digest(old/"settings.json"),
           replay=digest(old/"result.json"),code=files(),practice=digest(direct/"settings.json"),
           temp=info["temp"],engine=str(torch.__version__),long=LIMIT)
    out.mkdir(exist_ok=True)
    save(out/"settings.json",config)
    return cases,out,old,config,(reader,port),actor.w,bank


def verified(old,j):
    f=old/("case%d.json"%j)
    prior=load(f)
    source=old/("case%d_draft.json"%j)
    recent=old/("replay%d.json"%j)
    check=load(recent)
    assert check["stamp"]==digest(f) and digest(recent)==load(old/"result.json")["replays"][j]
    assert digest(source)==prior["rows"][0]["receipt"]
    log=load(source)
    row=prior["rows"][0]
    assert row["stage"]==log["stage"]=="draft"
    content=source.with_suffix(".private").read_bytes()
    assert row["text"]==log["text"]==sha256(content).hexdigest()
    assert prior["control"]==digest(f.with_suffix(".private"))
    good=int(bool(row["clean"] and row["entered"] and row["success"] and row["delivered"]
                and not row["typed_wrong"] and not row["pressing"] and not row["bad_press"]
                and row["opened"]==0))
    if good:
        assert check["checks"][0]["echo"]==len(content)
        assert content==load(f.with_suffix(".private"))["draft"].encode("ascii")
    return dict(original=digest(f),receipt=digest(source),paper=row["text"],replay=digest(recent),
                typed=good,entered=row["entered"],submitted=row["submitted"],wrong=row["typed_wrong"],
                pane=row["opened"],words=prior["physical"]["words"],characters=len(content),
                ticks=log["used"],dropped=log["dropped"],draws=row["draws"]),content.decode("ascii")


def read_view(w,bank,case,text):
    # Examiner positions the cursor and selects Files in a copy of the
    # environment. No policy gets the answer label or an editor string.
    scene=Reading(bank,layout(case,"item"),"Continue.",text)
    scene.x,scene.y=scene.tiles[scene.labels.index(2)]
    scene.step(np.array([0.,0.,1.]))
    scene.step(np.zeros(3))
    assert scene.viewing and scene.choices==[2] and not scene.down
    rgb=scene.frame()
    observed=read_page(w,rgb)
    correct=observed is not None and np.array_equal(observed,codes(text))
    proof=sha256(rgb.tobytes()).hexdigest()
    return observed,dict(legible=int(correct),size=-1 if observed is None else len(observed),
                     expected=len(text),frame=proof,light="" if observed is None else
                     sha256(np.asarray(observed,dtype="<i2").tobytes()).hexdigest())


def expose(pair,origin,raw):
    net,port=pair[0].net,pair[1]
    rest,rng=replay(origin)
    word=port.encode(raw) if len(raw) else []
    _,new=net(torch.tensor([[7,*word,7]]),rest)
    assert torch.equal(new[-1][0],rest[-1][0])
    assert torch.equal(origin[1],rng)
    return (new,rng),len(word)+2


def visit(old,d,config,pair,w,bank,path):
    j=d["i"]
    stamp=signature(config)
    case,start=verified(old,j)
    if inspect(path,stamp):
        assert load(path)["prior"]==case
        return digest(path)
    begin=time.monotonic()
    pages,summary=papers(d,start)
    initial=dict(settings=stamp,number=j,prior=case,**summary)
    tests={}
    trials={}
    detail={}
    if case["typed"]:
        # Generate the actual sequence from the same seed and question.
        # Re-encoding manuscript bytes can change the tokenisation.
        live,wrote,record,_=respond(pair,(None,initialize(config["seed"])),ask(d,"draft")["prompt"],LIMIT)
        assert wrote==start and record["text"]==case["paper"] and record["submitted"]
        assert record["draws"]==case["draws"]
        copy=replay(live)
        for mode in VIEWS:
            if mode=="absent":
                prior=replay(copy)
                detail[mode]=dict(legible=1,size=0,expected=0,frame="",light="",steps=0)
            else:
                seen,r=read_view(w,bank,d,pages[mode])
                if seen is None:
                    detail[mode]=dict(r,steps=0)
                    continue
                prior,steps=expose(pair,copy,seen)
                detail[mode]=dict(r,steps=steps)
            frozen=replay(prior)
            for k,question,limit in QUESTIONS:
                key=mode+"_"+k
                _,reply,report,lead=respond(pair,replay(prior),question,limit)
                grades=assess(d,mode,k,reply,report["submitted"],start)
                assert grades["answer"]==report["text"]
                tests[key]=dict(**grades,draws=report["draws"],blocked=report["blocked"],first=lead)
                trials[key]=reply
                assert state_distance(frozen[0],prior[0])==0 and torch.equal(frozen[1],prior[1])
            assert state_distance(live[0],copy[0])==0 and torch.equal(live[1],copy[1])
    pack_private(path,dict(**initial,replies=tests,views=detail,seconds=time.monotonic()-begin),trials)
    return digest(path)


@torch.inference_mode()
def run(root,f,i,c):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cases,out,old,cfg,pair,w,bank=prepare(root,f,i,c)
    proofs={}
    for j in ORDER:
        p=out/("case%d.json"%j)
        proofs[str(j)]=visit(old,cases[j],cfg,pair,w,bank,p)
        z=load(p)
        print(f,i,c,j,z["prior"]["typed"],z["eligible"],len(z["replies"]),
              sum(r["legible"] for r in z["views"].values()),round(z["seconds"],1),flush=True)
    save(out/"result.json",dict(config=signature(cfg),cases=proofs))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("course",choices=COURSES)
    a=cli.parse_args()
    run(a.root,a.family,a.seed,a.course)
