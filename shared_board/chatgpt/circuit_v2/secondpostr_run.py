"""SECONDPOSTR. Exact original gates, paired practice arms and state interventions."""
from pathlib import Path
from time import perf_counter
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import secondpostr_cases as c
import secondpost_fit as orig
from secondpost_run import controls
from secondpost_fit import (read,save,digest,stamp,index,groups,room,init,fit,word,m)


SEAL="60bf769f2a5f3e5cb08bb9e16ad2d6a89f087e3c70405c2acf60caab8578b8bf"


def place(h,i):
    return h/("v2secondpostr"+str(i))


def setup(h,i):
    reader,words,spec,train,held,settings=orig.setup(h,i)
    root=orig.place(h,i)
    assert read(root/"settings.json")==settings
    courses,deck=c.audit(i)
    assert courses["delayed"]==train and held==deck[:1728] and c.SIGN(deck)==SEAL
    for a in ("delayed","gru"):
        s=read(root/(a+".json"))
        assert s["start"]==stamp(init(i,a)) and s["bank"]==stamp(reader)
        assert s["settings"]==digest(root/"settings.json")
    method=dict(settings["method"])
    for name in ("foreshadow_cases","secondpostr_cases","secondpostr_run"):
        method[name]=digest(Path(__file__).with_name(name+".py"))
    info=dict(settings,method=method,count=len(deck),data=SEAL,original=digest(root/"settings.json"),
              old=digest(root/"delayed_replay.json"),earlier=c.SIGN(held))
    for a,data in courses.items():
        info["training_"+a]=c.SIGN(data)
        info["words_"+a]=sum(len(c.c.words(s))for x in data for s in x["messages"]+x["questions"])
    return reader,words,spec,courses,deck,info


@torch.no_grad()
def evaluate(h,i,reader,spec,held,features,arm,seal,reverse):
    p=place(h,i)
    name=arm if arm in c.ARMS or arm=="delayed" else "mixed"
    bank=orig.place(h,i)if arm=="delayed"else p
    receipt=bank/(name+".json")
    rec=read(receipt)
    assert rec["bank"]==stamp(reader)and rec["settings"]==digest(bank/"settings.json")
    assert rec["weights"]==digest(bank/(name+".npz"))
    valve=init(i,name)
    word.restore(bank/(name+".npz"),valve)
    valve.eval()
    assert stamp(valve)==rec["final"]
    t=perf_counter()
    parts=list(groups(list(range(len(held))),24))
    out=[None]*len(held)
    seals={}
    for batch in reversed(parts)if reverse else parts:
        rows=[held[j]for j in batch]
        assert len({z["panel"]for z in rows})==1
        scores,qgate,state,gate=controls(valve,reader,features,rows,arm)
        assert torch.isfinite(scores).all()
        seals[str(batch[0])]=[index(x)for x in state]
        pieces,ties,_,_=spec.decode(scores)
        for n,key in enumerate(batch):
            k=3*n
            out[key]=dict(words=pieces[k:k+3].tolist(),ties=ties[k:k+3].tolist(),
                          g=gate[n].tolist(),q=qgate[n].tolist())
    assert stamp(valve)==rec["final"]and stamp(reader)==rec["bank"]and all(out)
    proof=dict(settings=seal,seed=i,arm=arm,model=digest(receipt),review=seals,outputs=out)
    if arm=="delayed":
        old=read(bank/"delayed_exam.json")["proof"]
        assert read(bank/"delayed_replay.json")["signature"]==c.SIGN(old)
        assert out[:1728]==old["outputs"] and {k:seals[k]for k in old["review"]}==old["review"]
    file=p/(arm+"_exam.json")
    timing=perf_counter()-t
    if reverse:
        assert read(file)["proof"]==proof
        save(p/(arm+"_replay.json"),dict(seconds=timing,exam=digest(file),signature=c.SIGN(proof)))
    elif file.is_file():assert read(file)["proof"]==proof
    else:save(file,dict(proof=proof,seconds=timing))
    print(i,arm,"replay"if reverse else"exam",len(out),round(timing,2),flush=True)


def run(h,i,mode):
    assert mode in ("check","fit","exam","replay")
    reader,words,spec,courses,held,setting=setup(h,i)
    p=place(h,i)
    if mode=="check":
        train=courses["mixed"]
        orig.sanity(reader,m.Signals(train,words),train,i)
        print("verified",i,c.SIGN(setting),flush=True)
        return
    if mode=="fit":
        p.mkdir(exist_ok=True)
        if (p/"settings.json").exists():assert read(p/"settings.json")==setting
        else:save(p/"settings.json",setting)
        seal=digest(p/"settings.json")
        for a in ("mixed","stories","edits","gru"):
            room(p)
            train=courses[a]
            fit(p,i,a,reader,m.Signals(train,words),train,seal)
        return
    assert read(p/"settings.json")==setting
    seal=digest(p/"settings.json")
    features=m.Signals(held,words)
    for a in c.TESTS:
        room(p)
        z=p/(a+"_"+mode+".json")
        if z.is_file():
            old=p/(a+"_exam.json")
            assert read(old)["proof"]["settings"]==seal
            if mode=="replay":assert read(z)["exam"]==digest(old)
        else:evaluate(h,i,reader,spec,held,features,a,seal,mode=="replay")


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
