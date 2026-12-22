"""ROLEGAP. Diagnostic only. Replay the same printed pairs under different questions."""
from pathlib import Path
import sys
import argparse
import time
from collections import defaultdict
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rowbind_fit as f
from rowbind_fit import (former,orig,read,store,digest,signature,t,restore,PARENTS)
from versor_fit import N,source,sheets,ascii_light,task
from bookrack_fit import args

KEYS=("job","object","name")
GROUPS=(("practice",t.v.ASK),("earlier",t.v.NEW),("new",t.prior.FRESH),("outside",t.FRESH),
        ("bare",{k:(k,) for k in KEYS}))
CASES=(("original",0),("lower",0))+tuple((k,j) for k,items in GROUPS for j in range(len(items["name"])))
FILES=("rolegap_run","rowbind_fit","rowbind_cases","inset_cell","recto_cases","versor_fit",
                 "versor_cases","verso_cases","foreleaf_run")


def folder(h,a,i):
    return h/("v2rolegap"+a+str(i))


def spec(h,a,i,get=read):
    ref=f.folder(h,a,i)
    record=get(ref/"result.json")
    assert get(ref/"settings.json")==f.config(h,a,i,get)
    assert get(ref/"restart.json")==f.repeat(ref,record)
    for _,q in GROUPS:
        assert len(set(len(q[k]) for k in KEYS))==1
    return dict(actor=a,seed=i,prior=digest(ref/"restart.json"),n=len(CASES),threshold=15,
        config=signature([t.lock(),KEYS,GROUPS,CASES,N]),torch=str(torch.__version__),
        code={m:digest(Path(__file__).with_name(m+".py")) for m in FILES})


def lower(examples):
    out=[]
    for r in examples:
        who=r["name"]
        assert who[0].isupper() and who in r["page"]
        new=r["page"].replace(who,who.lower())
        assert len(new)==len(r["page"]) and all(a.lower()==b.lower() for a,b in zip(r["page"],new,strict=True))
        out.append(dict(r,page=new,name=who.lower(),line=who.lower()))
    return out


def sense(world,records):
    writer,light,tiles=world
    pages=[z["page"] for z in records]
    eye=source.Display(light,tiles,0,[pages,pages])
    image=[eye.read("own",j) for j in range(N)]
    cells=sheets([writer.pins.encode(x) for x in image])
    receipt=[eye.info["own",j]["exact"] for j in range(N)]
    return pages,image,cells,receipt


def readings(world,field,examples):
    pins=world[0].pins
    out=[]
    for n in range(0,len(examples),N):
        base=examples[n:n+N]
        cache={}
        for key,entry in (("plain",base),("lower",lower(base))):
            pages,img,cells,light=sense(world,entry)
            cache[key]=entry,pages,img,cells,light,field.deposit(*cells)
        for which,k in CASES:
            entry,pages,img,cells,light,bank=cache["lower" if which=="lower" else "plain"]
            for role in KEYS:
                if which in ("original","lower"):
                    prompts=[r["questions"][role] for r in entry]
                else:
                    prompts=[dict(GROUPS)[which][role][k]]*N
                cue=sheets([pins.encode(ascii_light(q)) for q in prompts]).x
                readout=field.attend(bank,cue)
                words=field.currents(readout)[0]
                for j,x in enumerate(entry):
                    target=x[role]
                    detail=task.examine(readout,pages[j],img[j],j,target,x["name"],pins,cells,words)
                    out.append(dict(j=x["j"],side=x["side"],what=role,form=which,k=k,
                       rendered=light[j],source=signature(x),**detail))
    return out


def original(rows,baseline):
    raw=[{k:v for k,v in z.items() if k not in ("form","k")} for z in rows if z["form"]=="original"]
    sort=lambda x:(x["j"],x["side"],x["what"])
    assert sorted(raw,key=sort)==sorted([z for z in baseline if z["what"] in KEYS],key=sort)


def evaluate(rows):
    # Bits 0 and 1 are the jobs, 2 and 3 objects, 4 and 5 names.
    index={(x["form"],x["k"],x["j"],x["what"],x["side"]):x for x in rows}
    assert len(index)==len(rows)==len(CASES)*24*6
    out=[]
    for mode,k in CASES:
        for j in range(24):
            block=[index[mode,k,j,what,side] for what in KEYS for side in range(2)]
            def bits(name):
                return sum(int(z[name])<<r for r,z in enumerate(block))
            out.append(dict(form=mode,index=k,j=j,copied=bits("spelling"),on_top=bits("strongest"),
                         person=bits("name_top"),seen=bits("rendered"),evidence=signature(block)))
    return out


def table(rows):
    index=defaultdict(list)
    for line in rows:
        index[line["form"],line["index"]].append(line)
    first=index["original",0]
    upper={x["j"]:0 for x in first}
    result=[]
    for mode,k in CASES:
        batch=index[mode,k]
        assert len(batch)==24 and [z["j"] for z in batch]==list(range(24))
        def count(v):
            return (v&15).bit_count()
        repaired=spoiled=originals=now=person=correct=equal=both=names=render=0
        for z,y in zip(batch,first,strict=True):
            old=y["copied"]
            new=z["copied"]
            repaired+=count(new&~old)
            spoiled+=count(old&~new)
            now+=count(new)
            originals+=count(old)
            person+=count(z["person"])
            correct+=count(z["on_top"])
            equal+=int(new&15==15)
            both+=int(new&48==48)
            names+=(new>>4).bit_count()
            render+=z["seen"].bit_count()
            if mode=="practice":
                upper[z["j"]]|=new
        assert repaired-spoiled==now-originals
        result.append(dict(form=mode,index=k,jobs_objects=now,all_four=equal,names=names,
          paired_names=both,selected_person=person,top=correct,gained=repaired,spoiled=spoiled,render=render))
    reachable=sum(((upper[z["j"]]&~z["copied"])&15).bit_count() for z in first)
    plain,lowered=result[:2]
    def avg(tag):
        parts=[z for z in result if z["form"]==tag]
        return sum(r["jobs_objects"] for r in parts)/len(parts)
    practice=avg("practice")
    prior=plain["jobs_objects"]
    delta=practice-prior
    advantage=practice-lowered["jobs_objects"]
    overall=dict(original=prior,familiar=practice,case=lowered["jobs_objects"],gain=delta,
              over_case=advantage,better=int(delta>=15 and advantage>0),upper=reachable,
              **{k:avg(k) for k in ("earlier","new","outside","bare")})
    return result,overall


def final(cfg,parts):
    return dict(settings=signature(cfg),samples=signature(parts),
          summary=[dict(reader=z["reader"],suite=z["suite"],**table(z["rows"])[1]) for z in parts])


def proof(q,item):
    return dict(source=digest(q/"result.json"),samples=item["samples"],
              checked=len(t.ARMS)*len(t.STUDY)*len(CASES)*144)


@torch.no_grad()
def run(h,a,i,restart):
    cfg=spec(h,a,i)
    q=folder(h,a,i)
    q.mkdir(exist_ok=True)
    if not restart and not (q/"settings.json").exists():
        store(q/"settings.json",cfg)
    assert read(q/"settings.json")==cfg
    world=orig.world(h,a,i,"open")
    ref=f.folder(h,a,i)
    panels=t.suites()
    parts=[]
    for mode in t.ARMS:
        p,key=(former.folder(h,a,i,"open"),"real") if mode=="reference" else (ref,mode)
        field=restore(p,read(p/"settings.json"),key)
        for suite in t.STUDY:
            before=time.monotonic()
            name=mode+"_"+suite+".json"
            prior=ref/name
            target=q/name
            if restart or not target.is_file():
                raw=readings(world,field,panels[suite])
                original(raw,read(prior)["data"])
                packet=dict(reader=mode,suite=suite,raw=signature(raw),prior=digest(prior),
                    setup=signature(cfg),rows=evaluate(raw))
                if not target.exists() and not restart:
                    store(target,packet)
                assert read(target)==packet
            entry=read(target)
            assert entry["prior"]==digest(prior) and entry["setup"]==signature(cfg)
            parts.append(entry)
            print(a,i,restart,mode,suite,table(entry["rows"])[1],round(time.monotonic()-before,2),flush=True)
    result=final(cfg,parts)
    if not restart and not (q/"result.json").exists():
        store(q/"result.json",result)
    assert read(q/"result.json")==result
    if restart:
        rep=proof(q,result)
        if not (q/"restart.json").exists():
            store(q/"restart.json",rep)
        assert read(q/"restart.json")==rep


if __name__=="__main__":
    run(**args())
