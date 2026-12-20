"""Run the one changed-lesson variant. Keep old exam and fresh scores separate."""
import sys
from pathlib import Path
import argparse,json
from hashlib import sha256
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from doorwayr_train import restore,BLIND,COURSE,digest
from doorwayr_cases import blind
from doorway_run import (settings as original,paths,prepared,repeat,subjects,visits,composed,
                      FAMILIES,KINDS,PORTIONS,PANEL,store,Menu,scene,line,codes,signature,prove,replay)
from doorway_train import restore as former


def settings(family,seed,portion,proof):
    cfg=original(family,seed,portion,proof)
    cfg["code"]["doorwayr_run"]=digest(Path(__file__))
    return dict(cfg,blind=BLIND,course=COURSE)


def fresh(folder,cfg,actor,bank,root):
    p=folder/"scope.json"
    if p.is_file():
        assert json.loads(p.read_bytes())["setup"]==signature(cfg)
        return
    before,_,first=former(root,cfg["family"],cfg["seed"],cfg["portion"])
    rows=[]
    for i,d in enumerate(blind()):
        current=Menu(bank,scene(d["group"]+700,True),d["prompt"])
        img=current.frame()
        txt=line(actor.w,img,68)
        seen=int(txt is not None and np.array_equal(txt,codes(d["prompt"])))
        values=[]
        for entry in (before,actor):
            start=entry.ready(None)
            proposed=entry.move(img,start)
            if i%24==0:
                twin=replay(current)
                twin.case["desired"]=-1
                twin.wish="decoy"
                assert np.array_equal(img,twin.frame())
                prove(proposed,entry.move(twin.frame(),replay(start)))
            move,st=proposed
            values.append(dict(levels=st.levels.tolist(),choice=st.choice,
                         began=int(bool(np.any(move))),pressure=float(move[2])))
        rows.append(dict(group=d["group"],intent=d["intent"],seen=seen,
                     image=sha256(img.tobytes()).hexdigest(),hidden=int(i%24==0),values=values))
    store(p,dict(setup=signature(cfg),former=first,rows=rows))


@torch.inference_mode()
def run(root,family,seed,portion):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    actor,bank,proof=restore(root,family,seed,"live" if portion=="visit" else portion)
    cfg=settings(family,seed,portion,proof)
    folder=root/("v2doorwayr"+portion+family+str(seed))
    folder.mkdir(exist_ok=True)
    p=folder/"settings.json"
    if p.exists():
        assert json.loads(p.read_bytes())==cfg
    else:
        store(p,cfg)
    if portion=="visit":
        reader,port,_=prepared(root,family+str(seed),"bare")
        asks=list(repeat())
        cards=list(subjects())
        for d in visits():
            composed(folder,cfg,actor,bank,(reader,port),d,asks[d["group"]],cards[d["group"]])
    else:
        fresh(folder,cfg,actor,bank,root)
        for view in PANEL:
            paths(folder,cfg,actor,bank,view)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=FAMILIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("portion",choices=PORTIONS)
    a=p.parse_args()
    run(a.root,a.family,a.seed,a.portion)
