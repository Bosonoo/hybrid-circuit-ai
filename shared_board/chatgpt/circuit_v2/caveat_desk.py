"""CAVEATDESK. Restore the same permitted notebook. Test gate effects at the next owner turn."""
import sys
from pathlib import Path
import time
import argparse

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from faintink_run import (deck,case,schedule,INTERVENTIONS,RECHECK,VARIANT,SIZE,LOCK,
      inputs,folder as initial,prepare,actors,digest,sig,read,save,alter,retrieve,actions,
      segment,s,evidence)
from caveat_fit import folder as study,restore,VERSIONS,config as course,verify
from caveat_cell import apply,owner,attach

TRIALS=("original","erase","denial")


def folder(h,a,i):
    return initial(h,a,i)/"caveat"


def config(h,a,i):
    p=initial(h,a,i)
    assert inputs(h,a,i)==read(p/"settings.json")
    record=read(p/"result.json")
    assert read(p/"restart.json")==dict(finished=sig(record),j=list(RECHECK))
    assert len(record["records"])==SIZE*3
    q=study(h,i)
    base=course(h,i)
    assert read(q/"settings.json")==base
    assert read(q/"result.json")=={k:sig(verify(q,k,base)) for k in VERSIONS}
    return dict(arm=a,seed=i,previous=digest(p/"result.json"),replay=digest(p/"restart.json"),
            course=sig(base),models=digest(q/"result.json"),gate=s.THRESHOLD,
            actor=VARIANT,source=LOCK,repeat=list(RECHECK),engine=str(torch.__version__),
            code={k:digest(Path(__file__).with_name(k+".py")) for k in ("caveat_desk",
              "caveat_fit","caveat_cell","faintink_run","faintink_cases","consult_run",
              "selfread_run","relevance_run","inviter_cell","notepad_run","afterimage_cell")})


def decision(w):
    return int(w.argmax()) if float(w.max())>=s.THRESHOLD else 2


def fork(net,body,fields,atlas,main,q,key,base):
    at,doc=main[:2]
    start=alter(at,None,"erase" if key=="denial" else key)
    card=case(q,key=="denial")
    original=s.first(net,atlas,card,s.replay(start),doc,"check")
    actual=s.first(body,atlas,card,s.replay(start),doc,"check")
    sham=s.first(body,atlas,card,s.replay(start),"X" if not doc else "","check")
    assert torch.equal(actual.light,sham.light) and actual.first==sham.first
    assert s.fingerprint(actual.page)==s.fingerprint(sham.page)==s.fingerprint(original.page)
    world=s.Reading(atlas,s.scene(card,"check"),card["check"],doc,cursor=start[1])
    rgb=world.frame()
    old=original.light
    if key!="denial":
        ref=base["probes"][key]
        assert old.tolist()==ref["route"] and original.first==ref["first"]
        assert s.picture(rgb)==ref["image"]
    if key in base["entries"]:
        e=base["entries"][key]
        assert old.tolist()==e["initial"] and e["first"]==original.first and s.picture(rgb)==e["visible"]
    raw=s.line(net.w,rgb,68)
    row=dict(before=old.tolist(),original=original.first,route=actual.light.tolist(),
             first=actual.first,image=s.picture(rgb),state=s.fingerprint(start[0]),modes={})
    if original.first<0:
        assert original.first==actual.first
        return row
    assert raw is not None
    stamp=owner(net.port,raw)[None]
    for kind,reader in fields.items():
        value=reader(stamp)[0]
        menu=apply(old,value)
        choice=decision(menu)
        assert choice in (2,original.first)
        if kind=="ordered":
            assert torch.equal(actual.light,menu) and choice==actual.first
        row["modes"][kind]=dict(first=choice,route=menu.tolist(),confidence=float(value.sigmoid()))
    return row


def identities(home,stem,prev,steps):
    if not steps:
        return 0
    old=prev["entries"]
    count=0
    words=evidence(home,stem,prev)
    with np.load(home/(stem+".npz"),allow_pickle=False) as tapes:
        for k,(row,moves,text) in steps.items():
            assert k in old
            a=old[k]
            for attr in ("before","visible"):
                assert row[attr]==a[attr]
            if row["first"]!=a["first"]:
                assert row["first"]==2
                continue
            assert words[k]==text and np.array_equal(tapes[k],moves)
            for attr in ("choice","opened","submitted","total_raw","ticks","moving","presses",
                         "early","down","view","wrong","typed","output","review","moved"):
                assert a[attr]==row[attr],attr
            count+=1
    return count


def invoke(p,base,net,body,fields,atlas,seen,stamp,j,q,restart):
    me=seen[j]
    peer=seen[j^1]
    stem="v%02d_%d"%(j,q)
    dest=p/(stem+".json")
    old=p.parent/dest.name
    assert digest(old)==base["records"][3*j+q]
    prev=read(old)
    key=sig([stamp,digest(old),me[2],peer[2],j,q])
    if not restart and not dest.exists():
        started=time.monotonic()
        branches={}
        steps={}
        if me[0]:
            initial_hash=s.fingerprint(me[0][0])
            branches={k:fork(net,body,fields,atlas,me,q,k,prev) for k in TRIALS}
            if q in schedule(j):
                steps=actions(body,atlas,me,peer,q,branches)
                assert steps["denial"][0]["initial"]==branches["denial"]["route"]
            assert s.fingerprint(me[0][0])==initial_hash
        same=identities(p.parent,stem,prev,steps)
        record=s.record(p,stem,steps) if steps else dict(entries={})
        save(dest,dict(key=key,j=j,q=q,probes=branches,start=me[2],peer=peer[2],old=digest(old),
             same=same,seconds=time.monotonic()-started,**record))
    z=read(dest)
    assert z["key"]==key and z["old"]==digest(old)
    assert bool(z["entries"])==bool(prev["entries"])
    n=0
    if z["entries"]:
        text=evidence(p,stem,z)
        if restart:
            if j in RECHECK:
                replayed=actions(body,atlas,me,peer,q,z["probes"])
                assert set(replayed)==set(z["entries"])
            else:
                replayed={}
                at=alter(me[0],None,"erase")
                segment(replayed,body,atlas,case(q,True),"denial","check",s.replay(at),me[1])
            with np.load(dest.with_suffix(".npz"),allow_pickle=False) as tapes:
                for k,(row,moves,words) in replayed.items():
                    assert row==z["entries"][k] and words==text[k] and np.array_equal(moves,tapes[k])
            n=len(replayed)
    return digest(dest),n


@torch.inference_mode()
def run(h,a,i,restart=False):
    items,seal=deck()
    assert seal==LOCK
    cfg=config(h,a,i)
    base=read(initial(h,a,i)/"result.json")
    p=folder(h,a,i)
    if restart:
        assert cfg==read(p/"settings.json")
    else:
        p.mkdir(exist_ok=True)
        save(p/"settings.json",cfg)
    location,prior,atlas,_,data,env=prepare(h,a,i)
    assert data==items
    writer=actors(location,prior,env)[VARIANT]
    seen=retrieve(location/"test",writer,atlas,items,inputs(h,a,i))
    fields={k:restore(h,i,k) for k in VERSIONS}
    subject=attach(writer,fields["ordered"])
    assert not hasattr(writer.net,"permission")
    checks=[]
    n=0
    stamp=sig(cfg)
    for j in range(SIZE):
        for q in range(3):
            raw,count=invoke(p,base,writer,subject,fields,atlas,seen,stamp,j,q,restart)
            checks.append(raw)
            n+=count
        if j%4==3:
            print(a,i,j+1,"verify" if restart else "play",n,flush=True)
    info=dict(settings=stamp,records=checks)
    if restart:
        assert read(p/"result.json")==info
        save(p/"restart.json",dict(source=digest(p/"result.json"),verified=n))
    else:
        save(p/"result.json",info)


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("h",type=Path)
    q.add_argument("a",choices=s.MODELS)
    q.add_argument("i",type=int,choices=(1,2,3))
    q.add_argument("--restart",action="store_true")
    run(**vars(q.parse_args()))
