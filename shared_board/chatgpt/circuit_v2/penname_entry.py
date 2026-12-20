"""A matched branch from a real, frozen BOOKPLATE reply into PENNAME.

The examiner checks the original typed actions only after closing the roll.
A missing original state never supplies language, cursor or a new attempt.
"""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import json
import sys
import time
import pickle
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from bookplate_cases import FAMILIES,VIEWS,displays,return_request,encounter
from bookplate_train import restore
from bookplate_world import Reading
from bookplate_run import settings,open_tabs,fingerprint,restore_state,digest,signature
from penname_cell import STEPS,WAIT,LIMIT,letter
from penname_drive import Outlet
from penname_feed import Writing,desired,step
from penname_cases import lock,layout
from penname_fit import LOCK,load,save,source
from penname_run import score
from penname_world import Paper


def get(path):
    return json.loads(path.read_bytes())


def setup(seed,arm,base):
    return dict(seed=seed,seal=LOCK,head=arm["sha"],typed=base,
        code=source("penname_feed","penname_entry","penname_drive","penname_world",
                    "penname_cell","penname_run","penname_cases","penname_fit"))


def identical(a,b):
    x,s,w=a
    y,t,v=b
    assert np.array_equal(x,y)
    assert s.nib==t.nib and fingerprint(s.page)==fingerprint(t.page)
    assert (w.x,w.y,w.n,w.pen,w.down,w.presses)==(v.x,v.y,v.n,v.pen,v.down,v.presses)


def roll(actor,outlet,scene,page):
    # No input from the target sheet, examiner, label or previous transcription.
    state=Writing(page)
    duplicate=0
    quiet=0
    holds=0
    twin=None
    generated=[]
    actions=[]
    while scene.n<WAIT+STEPS*LIMIT+10:
        c=desired(actor,state.page)
        if not state.nib.slot and state.nib.beat==STEPS//2:
            # Only round-trip objects generated inside this process.
            twin,other=pickle.loads(pickle.dumps((scene,state),protocol=5))
        a,new=step(actor,outlet,scene.frame(),state)
        scene.step(a)
        if twin is not None:
            b,other=step(actor,outlet,twin.frame(),other)
            twin.step(b)
            identical((a,new,scene),(b,other,twin))
            duplicate+=1
            if duplicate==10:
                twin=None
        actions.append(a)
        holds+=int(c is None and (a.any() or scene.down))
        if new.nib.slot>state.nib.slot and not new.nib.failed:
            assert letter(c)>=0
            generated.append(c)
        state=new
        if state.nib.failed:
            break
        if c is None:
            quiet+=1
            if quiet==10:
                break
    record=dict(n=scene.n,ended=int(state.page.pending==3),quiet=quiet,restart=duplicate,
                approach=state.nib.approach,fault=state.nib.failed,held=int(scene.down),
                strokes=scene.presses,leak=holds,last=fingerprint(state.page))
    return np.asarray(actions,np.float32).reshape(-1,3),bytes(k+32 for k in generated),record


def case(root,family,seed,panel):
    tag="live"+family+str(seed)
    src=root/("v2bookplate"+panel+tag)
    if panel=="book":
        for j,d in enumerate(displays()):
            base="exam"+str(j//9)
            key=base+"_"+str(d["role"])+d["view"]
            yield src,base,key,j,d["prompt"],encounter(j//9),d["body"],(None,None)
    else:
        previous=root/("v2bookplatevisit"+tag)
        for i in range(12):
            base="read"+str(i)
            record=get(src/(base+".json"))
            if not record["source"]:
                assert not record["parts"]
                continue
            state_file=previous/("visit"+str(i)+".pt")
            assert digest(state_file)==record["source"]
            for j,view in enumerate(VIEWS):
                chosen=(i+2)%12 if view=="other" else i
                body=(previous/("visit"+str(chosen)+"_0.private")).read_bytes().decode("ascii")
                if view=="hidden":
                    body=""
                yield (src,base,base+"_"+view,144+3*i+j,return_request(i)["prompt"],
                       encounter(i+16),body,restore_state(state_file))


def attempt(actor,bank,head,seed,row,cfg,store):
    src,base,key,j,prompt,spec,content,(prev,xy)=row
    out=store/(key+".json")
    tape=store/(key+".npy")
    text=store/(key+".private")
    if out.exists():
        p=get(out)
        assert p["cfg"]==signature(cfg) and p["trace"]==digest(tape) and p["text"]==digest(text)
        assert p["file"]==digest(src/(key+".json")) and p["index"]==j
        return digest(out)
    t=time.monotonic()
    scene=Reading(bank,spec,prompt,content,cursor=xy)
    entry,nav,way=open_tabs(actor,prev,scene)
    grid=layout(seed,j)
    pos=(scene.x,scene.y)
    fresh=Paper(grid,pos)
    if entry is None:
        pen=np.empty((0,3),np.float32)
        raw=b""
        meta=dict(n=0,ended=0,quiet=0,restart=0,approach=0,fault=0,held=0,
                  strokes=0,leak=0,last="")
    else:
        assert not scene.down
        pen,raw,meta=roll(actor,head,fresh,entry)
    # Only now compare with the corresponding archived run.
    f=src/(key+".json")
    prior=get(src/(base+".json"))
    assert prior["setup"]==signature(cfg["typed"]) and prior["parts"][key]==digest(f)
    doc=get(f)
    assert doc["way"]==way
    before=np.load(src/(key+".npy"),allow_pickle=False)
    assert sha256(before.tobytes()).hexdigest()==doc["trace"]
    assert np.array_equal(nav,before[:len(nav)])
    cmd=np.concatenate((nav,pen))
    if not tape.exists():
        with tape.open("xb") as output:
            np.save(output,cmd,allow_pickle=False)
    if not text.exists():
        with text.open("xb") as output:
            output.write(raw)
    assert np.array_equal(cmd,np.load(tape,allow_pickle=False)) and text.read_bytes()==raw
    ink=score(fresh.pen,raw.decode("ascii").upper(),grid)
    save(out,dict(cfg=signature(cfg),file=digest(f),index=j,trace=digest(tape),text=digest(text),
        start=list(pos),entry=fingerprint(entry) if entry is not None else "",menu=len(nav),
        **meta,**ink,seconds=time.monotonic()-t))
    return digest(out)


@torch.inference_mode()
def run(root,family,seed,panel):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert lock()==LOCK and panel in ("book","review")
    actor,bank,origin=restore(root,family,seed,"live",False)
    weights,arm=load(root,seed)
    head=Outlet(weights,seed)
    typed=settings(family,seed,"live",panel,origin)
    src=root/("v2bookplate"+panel+"live"+family+str(seed))
    assert (src/"complete.json").is_file() and get(src/"settings.json")==typed
    store=root/("v2penname"+panel+family+str(seed))
    store.mkdir(exist_ok=True)
    cfg=setup(seed,arm,typed)
    save(store/"settings.json",cfg)
    all_rows={}
    for row in case(root,family,seed,panel):
        all_rows[row[2]]=attempt(actor,bank,head,seed,row,cfg,store)
        if len(all_rows)%24==0:
            print(family,seed,panel,len(all_rows),flush=True)
    assert len(all_rows)==144 if panel=="book" else len(all_rows)%3==0 and len(all_rows)<=36
    save(store/"complete.json",dict(config=signature(cfg),parts=all_rows,prior=digest(src/"complete.json")))
    print("done",family,seed,panel,len(all_rows),flush=True)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("panel",choices=("book","review"))
    args=cli.parse_args()
    run(args.root,args.family,args.seed,args.panel)
