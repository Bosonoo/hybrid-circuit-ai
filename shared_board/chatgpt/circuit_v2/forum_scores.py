"""FORUM. Grade held impressions, physical contacts and isolated transfers."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from compass_scores import grades,counts,have,recover,proof
from forum_run import (menu,name_of,directory,scene,PANELS,TESTS,POSITIVE,BASE,MAIN,CONTROL,
                       DONORS,CROSS,KINDS,plan,PARENTS,signature,trace_key)
import forum_train as train
import report


def training(base,t):
    a,i=base["arm"],base["seed"]
    p=train.folder(Path("."),a,i)
    if not have(p/"settings.json"):
        return
    cfg=report.read(p/"settings.json")
    old=train.school.folder(Path("."),a,i)
    parent=report.read(old/"settings.json")
    data=report.read(old/"result.json")
    hand=data["history"][-1]["held"]["digest"]
    assert hand==proof(old/"held.f32") and data["config"]==signature(parent)
    assert cfg==dict(train.config(parent,hand,i),initial=train.raw_weights(train.addition(i,"local")))
    t["settings"].append(dict(**base,**report.subset(cfg,
        "prior body hand steps batch base held count width rate warm wd clip engine groups fast slow initial"),
        mix=signature(cfg["scenes"]),**cfg["sources"]))
    if not have(p/"result.json"):
        return
    done=report.read(p/"result.json")
    assert done["config"]==signature(cfg) and done["repeat"]==list(range(101,111))
    batch=done["rows"]
    assert [r["step"] for r in batch]==list(range(1,1601))
    origin=signature([r["scene"] for r in batch])
    marks={}
    for k in KINDS:
        net=batch[-1][k]["sha"]
        assert proof(p/(k+".f32"))==net
        marks[k]=net
        tail=batch[-100:]
        t["fits"].append(dict(**base,method=k,final=net,course=origin,repeat=len(done["repeat"]),
            seconds_together=done["seconds"],updates=len(batch),cases=48*len(batch),
            frames=48*sum(r["frames"] for r in batch),tail=48*len(tail),
            tail_hits=sum(r[k]["right"] for r in tail),prior=sum(r["old"] for r in tail)))
        t["updates"].extend(dict(**base,method=k,**report.subset(r,"step frames scene old"),**r[k]) for r in batch)
    return cfg,marks


def left_right(world,target):
    both=world["legend"]
    agree=both==target[:,None]
    assert (agree.sum(1)==1).all()
    side=agree.argmax(1)
    # Resolve on the recipient's display, never the donor's.
    return side


def swap(world,trace,observed,source,source_world):
    n=len(world["side"])
    j=np.arange(n)^1
    h=world["tracks"].shape[1]
    s=source_world["tracks"].shape[1]
    target=source_world["answer"][j]
    side=left_right(world,target)
    assert np.array_equal(side,world["side"][j])
    assert np.array_equal(source_world["answer"],world["answer"])
    b=grades(world,trace,True)
    predicted=trace["current"][0].argmax(1)==target
    different=target!=world["answer"]
    recipient=observed["answer"][h]==world["answer"]
    donor=source["answer"][s,j]==target
    def paired(good):
        return good.reshape(-1,2).all(1)
    assert np.array_equal(different[::2],different[1::2])
    yes=paired(different&recipient&donor)
    return dict(new_identity=predicted,new_contact=b["proper"],both=predicted&b["proper"],
                bad=b["bad"],stuck=b["stuck"]),different[::2],yes


def taken(bits,mask):
    total=int(mask.sum())
    def count(key):
        return int(bits[key].reshape(-1,2)[mask].sum())
    pair=int(bits["both"].reshape(-1,2)[mask].all(1).sum())
    return dict(pairs=total,changed=count("new_identity"),landed=count("new_contact"),
                both=count("both"),together=pair,unsafe=count("bad"),stuck=count("stuck"),
                by_hand=int(total>=12 and count("new_contact")*2>=3*total),
                including_answer=int(total>=12 and count("both")*2>=3*total))


def decisions(items,carry):
    out=[]
    def primary(deck,method,opt="normal"):
        return items[deck,method,opt]
    for method in MAIN:
        for opt in ("normal","side"):
            pos=[primary(k,method,opt) for k in POSITIVE]
            neg=[primary(k,method) for k in ("quiet","withdraw")]
            cold=primary("isolated",method)
            hot=primary("isolated",BASE)
            isolated=cold["chase"]-hot["chase"]
            minimum=min(r["pairs"] for r in pos)
            quiet=neg[0]["quiet"]
            faulty=sum(r["stuck"] for r in pos+neg+[cold])
            banned=sum(r["raw_bad"]+r["bad"]+r["early"] for r in pos+neg)+cold["early"]
            out.append(dict(method=method,variant=opt,minimum=minimum,quiet=quiet,stuck=faulty,
                  prohibited=banned,chase_delta=isolated,
                  passed=int(minimum>=116 and quiet>=244 and faulty==banned==0 and isolated>=0)))
    _,local,shared=[x for x in out if x["variant"]=="normal"]
    gains={}
    for k in ("regular","fresh","reverse","aside","aside_reverse"):
        for score in ("first","pairs"):
            gains[k+"_"+score]=primary(k,"shared")[score]-primary(k,"local")[score]
    safety=shared["prohibited"]+shared["stuck"]-local["prohibited"]-local["stuck"]
    meets=gains["regular_pairs"]>=-2 and safety<=0
    for k in ("fresh","aside"):
        meets=meets and gains[k+"_first"]>=12 and gains[k+"_pairs"]>=6
    gains.update(extra=safety,advantage=int(meets))
    tr=[]
    for k in KINDS:
        for typ in ("slow","intention"):
            modes=("swap","foreign") if typ=="slow" else ("intention","foreign_intention")
            ls=[r for (deck,method,probe),r in carry.items() if method==k and probe in modes]
            assert len(ls)==len(CONTROL)+len(DONORS)
            erase=min(primary(p,k)["first"]-primary(p,k,"zero")["first"] for p in CONTROL)
            tr.append(dict(method=k,part=typ,arm_tests=len(ls),eligible=min(v["pairs"] for v in ls),
                    contacts=sum(r["by_hand"] for r in ls),coherent=sum(r["including_answer"] for r in ls),
                    least_loss=erase if typ=="slow" else "",
                    effect=int(all(v["by_hand"] for v in ls) and (typ=="intention" or erase>=12))))
    return out,gains,tr


def one(arm,seed,t):
    base=dict(arm=arm,seed=seed)
    pair=training(base,t)
    path=directory(Path("."),arm,seed)
    if not pair or not have(path/"settings.json"):
        return
    cfg,weights=pair
    stamp=report.read(path/"settings.json")
    assert stamp==plan(cfg,weights)
    known={}
    hashes={}
    panels={}
    carry={}
    for deck,method,probe in menu():
        name=name_of(deck,method,probe)
        dest=path/(name+".json")
        if not have(dest):
            continue
        doc,a=recover(path,name,stamp)
        assert (doc["deck"],doc["method"],doc["probe"])==(deck,method,probe)
        hashes[name]=proof(dest)
        world=scene(deck)
        assert train.d.proof(world)==cfg["scenes"][deck]
        j=world["tracks"].shape[1]
        assert doc["restart"]==(1 if deck=="isolated" else 3)
        expected=trace_key({k:a[k] for k in ("commands","answer","current","authority","place")})
        assert expected==doc["commands"]
        if probe=="normal":
            known[deck,method]=a
            if method==BASE and deck in PANELS:
                p=Path("v2compass"+arm+str(seed))/(deck+"_held_normal.json")
                old=report.read(p)
                assert old["key"]==expected and proof(p.with_suffix(".npz"))==old["trace"]
        ref=known[deck,method]
        baseline=known[deck,BASE]
        assert np.array_equal(a["commands"][:j],baseline["commands"][:j])
        assert np.array_equal(a["volts"],baseline["volts"])
        for field in ("fast","slow"):
            assert np.array_equal(a[field],ref[field]) and np.abs(a[field]).max()<=1.00001
        if probe=="sham":
            assert trace_key(a)==trace_key(ref)
        if probe=="side":
            assert np.array_equal(a["current"],ref["current"])
        head=dict(**base,method=method,deck=deck,probe=probe)
        if probe in ("swap","intention",*CROSS):
            donor=DONORS[deck] if probe in CROSS else deck
            src=known[donor,method]
            if probe in CROSS:
                assert np.array_equal(ref["slow"],src["slow"])
            b,allpairs,eligible=swap(world,a,ref,src,scene(donor))
            if probe in ("intention","foreign_intention"):
                assert np.array_equal(a["current"][0],src["current"][0][np.arange(len(world["answer"]))^1])
            r=taken(b,eligible)
            carry[deck,method,probe]=r
            t["swap"].append(dict(**head,**r))
            t["opposite"].append(dict(**head,**taken(b,allpairs)))
        bits=grades(world,a)
        r=counts(bits)
        panels[deck,method,probe]=r
        if deck=="isolated":
            for k in ("first","select","tie","approach","closer","reach","opportunity","dwell",
                      "press","release","proper","bad","quiet","pre","transferred","raw_bad"):
                r[k]=""
        else:
            t["conditional"].append(dict(**head,n=r["first"],select=int((bits["first"]&bits["select"]).sum()),
                      proper=int((bits["first"]&bits["proper"]).sum())))
        t["panels"].append(dict(**head,**r,restart=doc["restart"],seconds=doc["seconds"],
                                  archive=doc["trace"],record=doc["key"]))
    if not have(path/"complete.json"):
        return
    assert hashes==report.read(path/"complete.json") and len(hashes)==len(list(menu()))
    results,gains,transfer=decisions(panels,carry)
    t["decision"].extend(dict(**base,**x) for x in results)
    t["advantage"].append(dict(**base,**gains))
    t["transfer"].extend(dict(**base,**x) for x in transfer)


def emit():
    columns=defaultdict(list)
    for i in range(1,4):
        for arm in PARENTS:
            one(arm,i,columns)
    print("FORUM",len(columns["fits"]),len(columns["panels"]),len(columns["decision"]))
    for k,v in columns.items():
        if k=="updates":
            for j in range(0,len(v),2000):
                report.output("forum_updates_"+str(j//2000+1).zfill(2)+".csv",v[j:j+2000])
        elif v:
            report.output("forum_"+k+".csv",v)


if __name__=="__main__":
    emit()
