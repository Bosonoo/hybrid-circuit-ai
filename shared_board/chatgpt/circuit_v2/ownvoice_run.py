"""Measure a recoverable feature of the writer. Decoder never participates in selecting actions."""
from pathlib import Path
import argparse
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from ownvoice_read import FIELDS,WIDTHS,GUIDES,OPEN,RESERVE,TOTAL,RIDGE,TOL
from surpriser_run import (models,identity,folder as parent,MODELS,first,cases,digest,save,
          read,sig,proof,sample,streams,TEMPERATURE,THRESHOLD,ORIGINAL)
from surprise_cases import grade
from coda_cases import NEXT,ENDS,OBJECTS
from notepad_cell import Memory,STEPS
from notepad_course import visible,codes
from notepad_desk import replay,scene
from surpriser_cell import PATHS
from twins_cases import line

assert STEPS==12 and PATHS==8


def folder(h,a,i):
    return h/("v2ownvoice"+a+str(i))


def settings(h,a,i):
    prior=parent(h,a,i)/"proposals"
    assert read(prior/"settings.json")==identity(h,a,i)
    assert read(prior/"restart.json")["proof"]==digest(prior/"result.json")
    return dict(model=a,seed=i,prior=digest(prior/"result.json"),checked=digest(prior/"restart.json"),
            design=ORIGINAL,forms=sig([NEXT[1],ENDS,OBJECTS]),steps=STEPS,paths=PATHS,
            temperature=TEMPERATURE,gate=THRESHOLD,ridge=RIDGE,tolerance=TOL,
            practice=OPEN,transfer=RESERVE,guides=GUIDES,widths=list(WIDTHS),fields=list(FIELDS),
            engine=str(torch.__version__),code={k:digest(Path(__file__).with_name(k+".py")) for k in
               ("ownvoice_run","ownvoice_read","surpriser_run","surpriser_cell","surprise_run",
                "daybook_cell","notepad_course","notepad_cell","twins_cases")})


def same(x,y):
    return len(x)==len(y) and all(len(a)==len(b) and all(torch.equal(j,k) for j,k in
        zip(a,b,strict=True)) for a,b in zip(x,y,strict=True))


def pressure(charges):
    return charges-charges.mean(-1,keepdim=True)


def roll(actor,start,rng,given=None):
    live=start
    emitted=[]
    current=2
    plain=[]
    stopped=False
    for j in range(STEPS):
        volt,live=actor.net(torch.tensor([[current]]),live)
        z=volt[0,-1]
        if j==0:
            begin=proof(z.contiguous())
        if given is None:
            current,rng=sample(z,rng,actor.port.mask)
        else:
            current=int(given[j])
        emitted.append(current)
        if current==3:
            stopped=True
            break
        assert current>=8 and actor.port.mask[current]
        plain.extend("\n" if x==97 else chr(int(x)+32) for x in actor.port.output[current])
    # Feed back the actual last piece. In the complete cases this includes
    # the accepted stop. A capped example is never credited as a success.
    _,live=actor.net(torch.tensor([[current]]),live)
    return live,dict(ids=emitted,stopped=stopped,text="".join(plain),first=begin),rng


def replay_cut(net,start,receipt):
    # Surpriser's within-checkpoint ablation holds initial weights.
    strength=start[-1][-1]
    state=start
    for current in [2,*receipt["ids"]]:
        _,state=net(torch.tensor([[current]]),state)
        assert torch.equal(strength,state[-1][-1])
    return state


def substitute(state,x):
    return state[:-1]+(state[-1][:-1]+(x,),)


def classify(w,alt_net,initial,subject,raw,hero,rng,given):
    initial_strength=initial[-1][-1]
    final,receipt,rng=roll(w,replay(initial),rng,given)
    cut=replay_cut(alt_net,replay(initial),receipt)
    assert same(substitute(final,initial_strength),cut)
    post=final[-1][-1]
    record=grade(hero,receipt["text"],receipt["stopped"])
    label=record["item"]
    # Only a printed question now. No paper, receipt, target string or item input.
    route,new=w.net.scan(raw,final,False)
    check,control=w.net.scan(raw,cut,False)
    assert torch.equal(route,check) and same(new,control)
    answer,text,stop=roll(w,replay(new),rng.clone())
    twin,other,finish=roll(w,replay(control),rng.clone())
    equal=int(same(answer,twin) and text==other and torch.equal(stop,finish))
    assert equal
    choice=int(route.argmax()) if float(route.max())>=THRESHOLD else 2
    eligible=int(label>=0 and text["stopped"] and text["text"]==line(dict(hero=hero),label))
    m=Memory(*new[-1][:-1])
    lamps=(pressure(post),pressure(post)-pressure(initial_strength),
           pressure(initial_strength),pressure(cut[-1][-1]),pressure(new[-1][-1]),m.read,m.recent)
    traces={k:v.flatten().tolist() for k,v in zip(FIELDS,lamps,strict=True)}
    assert all(len(traces[k])==d for k,d in zip(FIELDS,WIDTHS,strict=True))
    effect=float((post-initial_strength).abs().max())
    report=dict(trial=subject,word=sig(receipt["text"]),stopped=int(receipt["stopped"]),
         beginning=receipt["first"],used=len(receipt["ids"]),pressures=effect,
         requested=choice,continued=eligible*int(choice==0),exact=eligible,item=label,same=equal,
         ending=sig(text["text"]),finished=int(text["stopped"]),next_state=proof(new[-1][-1]),
         shift=float((new[-1][-1]-control[-1][-1]).abs().max()))
    return report,traces


def one(path,held,ablated,atlas,r,i,j,base,stamp):
    name="trial%02d"%j
    output=path/(name+".json")
    private=path/(name+".private")
    source=base/"held"/("case%02d.json"%j)
    known=read(source)
    assert digest(source.with_suffix(".private"))==known["outputs"]
    ref=known["visits"]["open"]
    raw0=read(source.with_suffix(".private"))
    if not output.exists():
        now=time.monotonic()
        obs,obs0=first(held,atlas,r,r["open"])
        for k,v in obs0.items():
            assert v==ref[k]
        assert obs.first>=0
        initial=obs.page.language
        raw=visible(held.desk,atlas,scene(r,"check"),NEXT[1][j%4],False)
        probes=[]
        samples={k:[] for k in FIELDS}
        gen=streams(i,j)
        for k in range(GUIDES+2):
            given=None
            seed=gen[max(0,k-GUIDES)]
            if k<GUIDES:
                plain=r["hero"]+" found the "+OBJECTS[k]+"."
                given=[*held.port.encode(codes(plain)),3]
                assert len(given)<=STEPS
            rng=torch.Generator().manual_seed(seed).get_state()
            item,row=classify(held,ablated.net,initial,k,raw,r["hero"],rng,given)
            assert item["beginning"]==ref["first_scores"]
            if k<GUIDES:
                assert item["item"]==k
            else:
                key="sample"+str(k-GUIDES)
                assert item["word"]==sig(raw0["open_"+key])==ref[key]["answer"]
                assert item["item"]==ref[key]["item"] and item["used"]==ref[key]["used"]
                assert item["stopped"]==ref[key]["ended"]
            probes.append(item)
            for key in FIELDS:
                samples[key].append(row[key])
        assert all(z==samples["prior"][0] for z in samples["prior"]+samples["cut"])
        save(private,samples)
        save(output,dict(j=j,setup=stamp,source=digest(source),role=obs.first,parity=1,
              form=j%4,image=ref["image"],signals=digest(private),alternatives=probes,
              seconds=time.monotonic()-now))
    trial=read(output)
    assert trial["setup"]==stamp and trial["source"]==digest(source)
    assert trial["j"]==j and trial["signals"]==digest(private)
    return digest(output)


@torch.inference_mode()
def run(h,a,i):
    cfg=settings(h,a,i)
    actors,atlas,_=models(h,a,i)
    ref=parent(h,a,i)/"proposals"
    dest=folder(h,a,i)
    dest.mkdir(exist_ok=True)
    save(dest/"settings.json",cfg)
    tasks,sheet=cases(h)
    assert sig(sheet)==ORIGINAL and len(tasks)==TOTAL
    receipts=[]
    for j,r in enumerate(tasks):
        records=one(dest,actors["held"],actors["ablated"],atlas,r,i,j,ref,sig(cfg))
        receipts.append(records)
        if j%4==3:
            print(a,i,j+1,flush=True)
    save(dest/"result.json",dict(settings=sig(cfg),records=receipts))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("h",type=Path)
    parser.add_argument("a",choices=MODELS)
    parser.add_argument("i",type=int,choices=(1,2,3))
    run(**vars(parser.parse_args()))
