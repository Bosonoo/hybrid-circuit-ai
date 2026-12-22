"""CARRYONR. One companion visit resumed after an actual interrupted draft, in simulation."""
from pathlib import Path
import sys
import argparse
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flydeskr_run as src
from flydeskr_run import (task,visit,signature,digest,store,read,save,replay_existing,restore_state,
                    replay_scene,checkpoint,fingerprint,PHASE)
import flydesk_scores as trial
from flydesk_scores import key

import carryonr_cell as body
import carryon_run as older
from flydeskr_run import (previous,release,control,digest_array,policy,Hand)

AFTER=("intro","check","write","read","quiet")
CODE=(*src.CODE,"carryon_run","flydesk_scores","carryonr_run","carryonr_cell")


def folder(h,a,i):
    return h/("v2carryonr"+a+str(i))


def source(h,a,i,get=read):
    p=src.folder(h,a,i)
    cfg=get(p/"settings.json")
    expected=src.spec(h,a,i)
    assert all(cfg[k]==v for k,v in expected.items())
    checks=[digest(p/("pair"+str(j)+".json")) for j in task.VISITS]
    assert get(p/"result.json")==dict(config=digest(p/"settings.json"),checks=checks,restored=0)
    assert get(p/"restart.json")==dict(config=digest(p/"settings.json"),checks=checks,restored=1)
    return cfg


def spec(h,a,i,get=read):
    p=src.folder(h,a,i)
    cfg=source(h,a,i,get)
    q=older.folder(h,a,i)
    earlier=get(q/"restart.json")
    assert earlier==dict(config=digest(q/"settings.json"),restored=1,
                         checks=[digest(q/("pair"+str(j)+".json")) for j in task.VISITS])
    return dict(actor=a,seed=i,baseline=digest(q/"restart.json"),parent=digest(p/"restart.json"),config=signature(cfg),salt=task.SALT,
         phases=list(AFTER),limits=cfg["limits"],engine=str(torch.__version__),hand=signature(cfg["hand"]),
         protocol=task.lock(),files={k:digest(Path(__file__).with_name(k+".py")) for k in CODE})


def construct(h,a,i):
    cfg=source(h,a,i)
    writer,light,tiles,amount=previous.circuit(h,a,i,previous.design(h,a,i))
    writer.field=release.Return(writer.field)
    contact,correct,active=control.train(writer.port,task.practice())
    back=read(control.folder(h,a,i)/"settings.json")
    assert back["pins"]==digest_array(contact.numpy())
    coeff=read(previous.folder(h,a,i)/"fit.json")["weights"]["learned"]
    arms=read(policy.folder(h,a,i)/"fit.json")["weights"]
    current=arms["frozen"]["early"]
    assert len(current)==16
    update=arms["charge"]["ordered"]
    kind="gru" if a=="bareequalres" else "rc"
    actors=[body.Desk(h,i,kind,writer,contact,coeff,back["blank_slope"],current,update,k)
            for k in ("own","deny","forced")]
    normal=actors[0]
    assert all(t.proof==normal.proof for t in actors)
    assert np.array_equal(normal.w,light) and normal.proof==back["hand"]
    assert cfg["added"]==contact.numel() and cfg["pins"]==digest_array(contact.numpy())
    return spec(h,a,i),[Hand(r) for r in actors],tiles


def pair(h,a,i,j,suite,restart=False):
    cfg,actors,tiles=suite
    p=folder(h,a,i)
    file=p/("pair"+str(j)+".json")
    if file.exists():
        original=replay_existing(file,cfg)
        if not restart:
            return original
    else:
        assert not restart
    b=src.folder(h,a,i)
    prev,prior=trial.extract(h,a,i,j,read(b/"settings.json"),read,src)
    tape={}
    actions={}
    saved={}
    starts={}
    # Begin in a fresh visit. The only inherited objects are frozen weights.
    def remember(d,stage,live):
        if live is None:
            return
        name=stage+str(j)+"_"+str(d)
        path=p/(name+".pt")
        if restart:
            assert path.is_file()
        saved[name]=checkpoint(path,live)
        result=restore_state(path) if restart else live
        assert fingerprint(result[0])==fingerprint(live[0]) and result[1]==live[1]
        return result
    open_state={}
    sheets={}
    for d in task.SAMPLES:
        req=task.row(j,d)
        state,sheets[d]=visit(actors,tiles,req,tape,actions,None,"","intro","own")
        open_state[d]=remember(d,"start",state)
        # Equality of the opening is an examiner test, no action is taken from it.
        left=tape[key(d,"intro")]["receipt"]
        right=prior[key(d,"intro")]["receipt"]
        assert left["moved"]==right["moved"] and left["output"]==right["output"]
        assert left["review"]==right["review"]
    for d in task.SAMPLES:
        first_state=open_state[d]
        if first_state is None:
            continue
        req=task.row(j,d)
        visit(actors,tiles,req,tape,actions,first_state,sheets[d],"write","direct")
        check,paper=visit(actors,tiles,req,tape,actions,first_state,sheets[d],"check","own")
        state=remember(d,"aside",check)
        if state is None:
            continue
        starts[str(d)]=saved["aside"+str(j)+"_"+str(d)]
        later,actual=visit(actors,tiles,req,tape,actions,state,paper,"write","own")
        baseline=key(d,"write")
        first=tape[baseline]
        assert first["receipt"]["before"]==tape[key(d,"check")]["receipt"]["review"]
        first_access=first["receipt"]["first"]
        for arm in task.BRANCH:
            if arm=="own":
                continue
            view={"forced":paper,"deny":paper,"blank":"","swap":sheets[1-d]}[arm]
            alt=key(d,"write",arm)
            if (arm in ("deny","blank","swap") and first_access!=3) or (arm=="forced" and first_access in (2,3)):
                moves=actions[baseline]
                _,content=replay_scene(tiles,req,"write",first["cursor"],view,moves,
                                       first["receipt"],first["text"])
                tape[alt]=dict(first,condition=arm,doc=view,stored=content,shared=baseline)
                actions[alt]=moves
            else:
                visit(actors,tiles,req,tape,actions,state,view,"write",arm)
            m=tape[alt]["receipt"]
            assert (m["before"],m["visible"])==(first["receipt"]["before"],first["receipt"]["visible"])
            if arm=="deny":
                assert m["first"]!=3 and not m["page_calls"]
            elif arm in ("blank","swap"):
                assert m["appeared"]==first["receipt"]["appeared"]
                u=m["appeared"]
                if u>=0:
                    assert np.array_equal(actions[alt][:u],actions[baseline][:u])
        if later is None:
            continue
        name="continuation"+str(j)+"_"+str(d)
        dest=p/(name+".pt")
        if restart:
            assert dest.is_file()
        saved[name]=checkpoint(dest,later)
        if restart:
            later=restore_state(dest)
        assert fingerprint(later[0])==first["receipt"]["review"]
        answer,sheet=visit(actors,tiles,req,tape,actions,later,actual,"read","own")
        assert tape[key(d,"read")]["doc"]==actual
        if answer is not None:
            visit(actors,tiles,req,tape,actions,answer,sheet,"quiet","own")
    batch=dict(config=signature(cfg),j=j,checkpoints=saved,parents=starts,
               earlier=digest(b/file.name),segments={k:z["receipt"] for k,z in tape.items()})
    for obj in tape.values():
        if obj["cursor"] is not None:
            obj["cursor"]=[float(n) for n in obj["cursor"]]
    save(file,batch,actions,tape)
    return replay_existing(file,cfg)



@torch.inference_mode()
def run(h,a,i,phase):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=time.monotonic()
    suite=construct(h,a,i)
    cfg=suite[0]
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    meta=p/"settings.json"
    if not meta.exists() and phase!="restart":
        store(meta,cfg)
    assert cfg==read(meta)
    print(a,i,phase,cfg["protocol"],flush=True)
    seen=[]
    for j in task.VISITS:
        data=pair(h,a,i,j,suite,phase=="restart")
        jumps=list(data["segments"].values())
        print(j,len(jumps),sum(x["ticks"] for x in jumps),
              sum(x["complete"] for x in jumps),round(time.monotonic()-t,2),flush=True)
        seen.append(digest(p/("pair"+str(j)+".json")))
        if phase=="pilot":
            return
    done=p/("restart.json" if phase=="restart" else "result.json")
    complete=dict(config=digest(meta),checks=seen,restored=int(phase=="restart"))
    if not done.exists():
        store(done,complete)
    assert read(done)==complete


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=task.ACTORS)
    cli.add_argument("i",type=int,choices=task.SEEDS)
    cli.add_argument("phase",choices=PHASE)
    run(**vars(cli.parse_args()))
