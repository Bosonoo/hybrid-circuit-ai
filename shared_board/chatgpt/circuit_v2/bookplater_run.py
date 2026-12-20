"""Revised training, old exams, fresh matched desktop choices.
The fresh action test stops at the first release. It tests no reply text.
"""
from pathlib import Path
from hashlib import sha256
import argparse,json,sys,time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bookplater_cases import trials,testing
from bookplater_train import restore,LOCK,source
from bookplate_run import (digest,store,signature,atomic,codes,line,replay,equal,settings as prior,
    identity as base,prepared,Reading,KINDS,FAMILIES,VIEWS,PANEL,STAGES,MOTION,BOUNDS,menu,
    history,file_groups,sealed,return_request,restore_state,perform,encounter)
from bookplate_train import restore as original

EXTRA=("before","after")


def settings(family,seed,kind,arm,origin):
    code=dict(base(),bookplater_run=digest(Path(__file__)))
    return dict(prior(family,seed,kind,arm,origin),
        cases=LOCK,code=code,training=source())


def choice_run(actor,bank,d):
    w=Reading(bank,testing(d["group"]),d["prompt"])
    state=actor.ready(None)
    first=w.frame()
    twin=replay(w)
    twin.wish="unrelated surface"
    twin.content="Different hidden sentence."
    twin.changed=True
    twin.case.update(expected="something else")
    assert np.array_equal(first,twin.frame())
    equal(actor.move(first,state),actor.move(twin.frame(),replay(state)))
    stamp=sha256(first.tobytes()).hexdigest()
    q=line(actor.w,first,68)
    read=int(q is not None and np.array_equal(q,codes(w.message)))
    start=0
    actions=[]
    duplicate=0
    for tick in range(MOTION):
        if tick==4:
            prior_state=replay(state)
            alt=replay(w)
        signal,state=actor.move(w.frame(),state)
        actions.append(signal)
        if 4<=tick<14:
            alt_signal,prior_state=actor.move(alt.frame(),prior_state)
            equal((signal,state),(alt_signal,prior_state))
            alt.step(alt_signal)
            duplicate+=1
        w.step(signal)
        if w.edge==1 and not start:
            start=tick+1
        if not w.down and (state.closed or start):
            break
    data=np.asarray(actions,dtype=np.float32)
    assert len(w.choices)==w.attempts<=1
    row=dict(group=d["group"],intent=d["intent"],initial=state.light.tolist(),choice=state.first,
          stamp=stamp,seen=read,restored=duplicate,hidden=1,held=int(w.down),first=start,
          moves=len(data),choice_id=w.choices[0] if w.choices else -1,accesses=w.visits,
          opened=w.opened,missed=w.missed,actions=sha256(data.tobytes()).hexdigest())
    return data,row


def fresh(actor,bank,folder,cfg):
    path=folder/"trial.json"
    if sealed(folder,"trial",cfg):
        return
    t=time.monotonic()
    rows=[]
    batch=[]
    for d in trials():
        data,row=choice_run(actor,bank,d)
        rows.append(row)
        batch.append(data)
    y=np.concatenate(batch)
    name=folder/"trace.npy"
    if not name.is_file():
        def put(q):
            with q.open("xb") as stream:
                np.save(stream,y,allow_pickle=False)
        atomic(name,put)
    assert np.array_equal(np.load(name,allow_pickle=False),y)
    store(path,dict(setup=signature(cfg),rows=rows,trace=digest(name),seconds=time.monotonic()-t))


def reexamine(actor,bank,folder,cfg):
    earlier=folder.with_name("v2bookplatervisit"+cfg["kind"]+cfg["family"]+str(cfg["seed"]))
    prior=json.loads((earlier/"settings.json").read_bytes())
    assert prior==dict(cfg,portion="visit")
    for i in range(12):
        base="read"+str(i)
        if sealed(folder,base,cfg):
            continue
        trial="visit"+str(i)
        link=json.loads((earlier/(trial+".json")).read_bytes())
        assert link["setup"]==signature(prior)
        parts={}
        if link["state"] is not None:
            restore_file=earlier/(trial+".pt")
            assert digest(restore_file)==link["state"]
            query=return_request(i)
            for view in VIEWS:
                n=(i+2)%12 if view=="other" else i
                body=(earlier/("visit"+str(n)+"_0.private")).read_bytes().decode("ascii")
                if view=="hidden":
                    body=""
                tag=base+"_"+view
                carry=restore_state(restore_file)
                _,_,parts[tag]=perform(actor,bank,folder,tag,query["prompt"],encounter(i+16),body,carry,"file")
        store(folder/(base+".json"),dict(setup=signature(cfg),group=i,parts=parts,source=link["state"]))
        print(cfg["family"],cfg["seed"],cfg["kind"],"review",i,len(parts),flush=True)


@torch.inference_mode()
def run(root,family,seed,kind,arm):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    loader=original if arm=="before" else restore
    actor,bank,origin=loader(root,family,seed,kind,arm=="erase")
    folder=root/("v2bookplater"+arm+kind+family+str(seed))
    folder.mkdir(exist_ok=True)
    cfg=settings(family,seed,kind,arm,origin)
    path=folder/"settings.json"
    if path.exists():
        assert cfg==json.loads(path.read_bytes())
    else:
        store(path,cfg)
    if arm in EXTRA:
        fresh(actor,bank,folder,cfg)
    elif arm=="menu":
        for view in PANEL:
            menu(actor,bank,folder,cfg,view)
    elif arm in ("book","erase"):
        file_groups(actor,bank,folder,cfg)
    elif arm=="review":
        reexamine(actor,bank,folder,cfg)
    else:
        reader,port,_=prepared(root,family+str(seed),"bare")
        history(actor,bank,folder,cfg,(reader,port))
    done=folder/"complete.json"
    if not done.exists():
        store(done,dict(setup=signature(cfg),complete=True))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",choices=(1,2,3),type=int)
    cli.add_argument("kind",choices=KINDS)
    cli.add_argument("arm",choices=STAGES+EXTRA)
    a=cli.parse_args()
    run(a.root,a.family,a.seed,a.kind,a.arm)
