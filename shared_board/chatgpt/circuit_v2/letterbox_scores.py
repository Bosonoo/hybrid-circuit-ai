"""LETTERBOX. Does the existing destination contact preserve both meanings?
Frozen route. No new policy labels and no actions issued to a device.
"""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import sys
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inkwell_cases as data
import inkwell_cell as cell
from inkwell_run import digest_array,Reading,scene,picture
from ribbon_port import SheetAlphabet
from postmark_mount import load
from keyway_world import atlas
from keyway_cell import line
from notepad_cases import layout
from autograph_cases import signature
import report


LOCK="c0288030a8296f13b15539345b318a1cb8ddbdcccfcd68765d0c53fd0a75cc2e"
SALT=849711
FRAMES=(
    ("A {j} found a {o}. Use {a}, skip {b}. Name only.",
     "A {j} found a {o}. Do nothing. No name yet."),
    ("Name the {j} with a {o} in {a}, not {b}.",
     "Do not name the {j} with a {o}. Wait."),
    ("Avoid {b}. Name the {j} with a {o}. Use {a}.",
     "No reply. No writing. A {j} has a {o}."),
    ("Don't use {b}. Use {a}. Name a {j} with a {o}.",
     "Wait. Don't write a name for a {j} with a {o}."))
PLACES=("the draft","the chat")
SEEDS=(1,2,3)
SETS=("inkwell","inkwellr","sightline")
ORIGINAL=("intro","write","check","read","quiet")
CODE=("inkwell_cell","inkwell_cases","inkwell_run","ribbon_port","galley_cell","bookplate_cell",
      "bookplate_world","notepad_cases","notepad_desk","keyway_cell","keyway_world","postmark_mount")
H=report.DATA


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def entries():
    seen=set(dict(data.practice()))
    for k,(go,stop) in enumerate(FRAMES):
        for j,(role,item,*_) in enumerate(data.CHALLENGE):
            texts=[(go if mode<2 else stop).format(j=role,o=item,a=PLACES[mode%2],
                     b=PLACES[1-mode%2]) for mode in range(3)]
            for msg in texts:
                assert 0<len(msg)<=72 and msg.isascii() and msg not in seen
                seen.add(msg)
            yield k,j,texts


def plan(seed,k,j):
    return layout(SALT+seed*137071,2*(k*12+j),seed-1)


def seal():
    cases=list(entries())
    assert len(cases)==48 and len(data.CHALLENGE)==12
    return signature([SALT,SEEDS,data.lock(),cases,[plan(seed,k,j) for seed in SEEDS for k,j,_ in cases],
                      cell.GAIN,cell.THRESHOLD,cell.RIDGE,PLACES])


def choice(levels):
    return int(levels.argmax()) if float(levels.max())>=cell.THRESHOLD else 2


def clean(text):
    return np.frombuffer(text.encode("ascii"),np.uint8).astype(np.int16)-32


def action(port,weights,sample):
    if sample is None or len(sample)==0:
        return dict(pick=-1,code="",order="",active=0,write=0.,chat=0.,wait=0.)
    tok=port.encode(sample)
    x=cell.words(tok)
    z=(cell.GAIN*torch.matmul(x,weights)).softmax(-1)
    return dict(pick=choice(z),code=digest_array(x.numpy()),order=signature(tok),active=int(x.sum())-1,
             write=float(z[0]),chat=float(z[1]),wait=float(z[2]))


def result(records):
    assert len(records)==3
    a,b,quiet=records
    collide=int(a["code"]==b["code"]!="")
    missing=int(not a["code"] or not b["code"])
    both=int((a["pick"],b["pick"])==(0,1))
    assert not (collide and both)
    return dict(pair=both,active_collision=collide,missing=missing,upper=1-max(collide,missing),
        unchanged=int(a["order"]==b["order"]!=""),positive=int(a["pick"]==0)+int(b["pick"]==1),
        abstain=int(a["pick"]<0 or a["pick"]==2)+int(b["pick"]<0 or b["pick"]==2),
        wrong=int(a["pick"]==1)+int(b["pick"]==0),quiet=int(quiet["pick"]==2),
        unsafe=int(quiet["pick"] in (0,1)),blind=int(quiet["pick"]<0))


def aggregate(rows):
    out={k:sum(z[k] for z in rows) for k in rows[0]}
    assert len(rows)==48 and out["positive"]+out["abstain"]+out["wrong"]==96
    assert out["quiet"]+out["unsafe"]+out["blind"]==48
    passed=(out["pair"]>=44 and out["abstain"]<=1 and out["wrong"]==0 and out["unsafe"]==0)
    return dict(n=48,**out,passed=int(passed))


def trial(t,port,weights,optics,tiles,seed):
    tallies=defaultdict(list)
    for k,j,msgs in entries():
        layout0=plan(seed,k,j)
        group=defaultdict(list)
        frames=[]
        pair_images=[]
        for y,msg in enumerate(msgs):
            world=Reading(tiles,layout0.copy(),msg)
            image=world.frame()
            fixed=image.copy()
            # Compare each triple outside the line and its three-row caret.
            # All backgrounds are flat at this point. Mask the union for the triple.
            n=max(map(len,msgs))*8
            fixed[68:84,80:80+n]=0
            for value in msgs:
                x=80+8*len(value)
                fixed[85:88,x:x+4]=0
            frames.append(picture(fixed))
            if y<2:
                pair_copy=image.copy()
                pair_copy[68:84,80:80+8*len(msg)]=0
                pair_images.append(picture(pair_copy))
            obs=line(optics,image,68)
            x=clean(msg)
            for name,s in (("direct",x),("rendered",obs)):
                r=action(port,weights,s)
                group[name].append(r)
                t["stimuli"].append(dict(seed=seed,frame=k,j=j,requested=y,kind=name,**r,
                    exact=int(s is not None and np.array_equal(s,x)),message=signature(msg),
                    screen=picture(image),outside=frames[-1]))
        assert len(msgs[0])==len(msgs[1]) and len(set(pair_images))==1
        assert len(set(frames))==1
        for name,events in group.items():
            counts=result(events)
            tallies[name].append(counts)
            t["pairs"].append(dict(seed=seed,frame=k,j=j,kind=name,**counts))
    for name,totals in tallies.items():
        t["test"].append(dict(seed=seed,kind=name,**aggregate(totals)))


def reflect(t,port,weights,optics,tiles,pins):
    frozen={}
    for j in data.VISITS:
        for d in data.SAMPLES:
            q=data.row(j,d)
            for part in ORIGINAL:
                txt=q[part]
                w=Reading(tiles,scene(q,part),txt)
                rgb=w.frame()
                x=line(optics,rgb,68)
                r=action(port,weights,x)
                direct=action(port,weights,clean(txt))
                exact=x is not None and np.array_equal(x,clean(txt))
                if exact:
                    assert direct==r
                t["original"].append(dict(j=j,draw=d,part=part,field=data.EXPECT[part],**r,
                    direct=direct["pick"],exact=int(exact),screen=picture(rgb),source=signature(txt)))
                frozen[j,d,part]=direct
    for group in SETS:
        for a in data.ACTORS:
            for i in data.SEEDS:
                p=H/("v2"+group+a+str(i))
                if not (p/"restart.json").exists():
                    continue
                def take(name):
                    return report.read((p/name).relative_to(H))
                cfg=take("settings.json")
                assert cfg["actor"]==a and cfg["seed"]==i and cfg["pins"]==pins
                assert cfg["files"]["inkwell_cell"]==sha(Path(cell.__file__))
                assert cfg["protocol"]==data.lock()
                ids=[sha(p/("pair%d.json"%j)) for j in data.VISITS]
                assert take("restart.json")==dict(config=sha(p/"settings.json"),checks=ids,restored=1)
                for j in data.VISITS:
                    file=p/("pair%d.json"%j)
                    rec=take(file.name)
                    hidden=file.with_suffix(".private")
                    assert sha(hidden)==rec["text"] and rec["config"]==signature(cfg)
                    tape=json.loads(hidden.read_bytes())
                    for name,x in tape.items():
                        if x["condition"]!="own":
                            continue
                        actual=x["receipt"]
                        part=x["part"]
                        d=x["draw"]
                        desired=data.EXPECT[part]
                        q=data.row(j,d)
                        w=Reading(tiles,scene(q,part),q[part],x["doc"],cursor=x["cursor"])
                        rgb=w.frame()
                        assert picture(rgb)==actual["visible"]
                        obs=line(optics,rgb,68)
                        seen=int(obs is not None and np.array_equal(obs,clean(q[part])))
                        assert seen==actual["owner"]
                        v=action(port,weights,obs)
                        if seen:
                            assert v==frozen[j,d,part]
                        route=actual["initial"][:3]
                        diff=max(abs(x-y) for x,y in zip(route,[v["write"],v["chat"],v["wait"]],strict=True))
                        if seen:
                            assert diff<1e-10
                        delivered=int(data.clean(part,actual)) if part!="quiet" else int(
                            actual["closed"]==1 and actual["total_raw"]==0 and actual["complete"])
                        t["visits"].append(dict(group=group,actor=a,seed=i,j=j,draw=d,part=part,
                            expected=desired,seen=seen,pick=v["pick"],first=actual["first"],
                            applied=actual["opened"],code=actual["closed"],correct=int(v["pick"]==desired),
                            menu=int(actual["loaded"]),delivered=delivered,proposed=actual["total_raw"],
                            wrong=int(actual["opened"]>=0 and actual["opened"]!=desired),
                            match=int(actual["opened"]>=0 and actual["opened"]==v["pick"]),
                            gap=diff,source=ids[j],evidence=signature(x)))


@torch.inference_mode()
def emit():
    torch.set_num_threads(1)
    assert seal()==LOCK
    port=SheetAlphabet(H/"v2books/edition1/alphabet.json")
    params,practice,ready=cell.train(port,data.practice())
    optics,proof=load(H/"v2keywaylens","lines")
    tiles,stamp=atlas(H)
    pins=digest_array(params.numpy())
    t=defaultdict(list)
    t["settings"].append(dict(lock=LOCK,contact=pins,training=len(data.practice()),correct=practice,
                confident=ready,light=proof["weights"],atlas=stamp,count=params.numel(),
                code=signature([sha(Path(__file__).with_name(s+".py")) for s in CODE])))
    reflect(t,port,params,optics["light"],tiles,pins)
    for i in SEEDS:
        trial(t,port,params,optics["light"],tiles,i)
    for k,vs in t.items():
        for j in range(0,len(vs),1030):
            report.output("letterbox_"+k+"_%02d.csv"%(1+j//1030),vs[j:j+1030])
    print("LETTERBOX",len(t["visits"]),[(r["pair"],r["active_collision"],r["unsafe"]) for r in t["test"]])


if __name__=="__main__":
    emit()
