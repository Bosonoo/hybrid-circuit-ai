"""FLYDESKR. Matched simulator exercise using the owner word veto."""
from pathlib import Path
import argparse
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flydesk_run as prior
from flydesk_run import (task,Hand,visit,stream,sight,save,replay_existing,read,store,digest,
                          replay_scene,checkpoint,restore_state,fingerprint,signature,TEMPERATURE,
                          PHASE,SEAL,EDITOR,LIMIT,policy,original,previous,release,control,digest_array)
import flydeskr_cell as body
CODE=(*prior.CODE,"flydeskr_cell","flydeskr_run","safekeep_cell","resonancer_cell")


def folder(h,a,i):
    return h/("v2flydeskr"+a+str(i))


def spec(h,a,i):
    b=prior.folder(h,a,i)
    cfg=prior.spec(h,a,i)
    live=read(b/"settings.json")
    assert all(live[k]==v for k,v in cfg.items())
    assert read(b/"restart.json")==dict(config=digest(b/"settings.json"),
             checks=[digest(b/("pair"+str(j)+".json")) for j in task.VISITS],restored=1)
    return dict(cfg,baseline=digest(b/"restart.json"),physical=digest(b/"settings.json"),
       memory=body.TOTAL,minimum=body.protect.THRESHOLD,retained=body.protect.ROWS,
       rotated=body.protect.rc.TURN,files={k:digest(Path(__file__).with_name(k+".py")) for k in CODE})


def construct(h,a,i):
    cfg=spec(h,a,i)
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
    cfg.update(practice=len(task.practice()),right=correct,confident=active,words=amount,
               hand=normal.proof,added=contact.numel(),pins=digest_array(contact.numpy()),
               previous=digest(control.folder(h,a,i)/"settings.json"))
    return cfg,[Hand(r) for r in actors],tiles


def pair(h,a,i,j,suite,restart=False):
    cfg,actors,tiles=suite
    p=folder(h,a,i)
    file=p/("pair"+str(j)+".json")
    if file.exists() and not restart:
        return replay_existing(file,cfg)
    if restart:
        assert file.exists()
        replay_existing(file,cfg)
    tape={}
    actions={}
    saved={}
    def keep(d,phase,carry):
        if carry is None:
            return
        key=phase+str(j)+"_"+str(d)
        path=p/(key+".pt")
        if restart:
            assert path.is_file()
        saved[key]=checkpoint(path,carry)
        if restart:
            for_resume[d,phase]=restore_state(path)
            assert fingerprint(for_resume[d,phase][0])==fingerprint(carry[0])
            assert for_resume[d,phase][1]==carry[1]
        else:
            for_resume[d,phase]=carry
    for_resume={}
    sheets={}
    for d in task.SAMPLES:
        req=task.row(j,d)
        first,sheets[d]=visit(actors,tiles,req,tape,actions,None,"","intro","own")
        keep(d,"start",first)
    for d in task.SAMPLES:
        if (d,"start") not in for_resume:
            continue
        req=task.row(j,d)
        start=for_resume[d,"start"]
        visit(actors,tiles,req,tape,actions,start,sheets[d],"quiet","own")
        later,page=visit(actors,tiles,req,tape,actions,start,sheets[d],"check","own")
        keep(d,"aside",later)
        for k,phase,doc in (("write","start",sheets[d]),("read","aside",page)):
            if (d,phase) not in for_resume:
                continue
            for arm in task.BRANCH:
                view={"own":doc,"forced":doc,"deny":doc,"blank":"","swap":sheets[1-d]}[arm]
                key=str(d)+"_"+k+"_own"
                first_access=tape[key]["receipt"]["first"] if arm!="own" else -1
                share=(arm in ("blank","swap","deny") and first_access!=3) or (
                       arm=="forced" and first_access in (2,3))
                if share:
                    # Identical policy inputs up to the first decision. A screen
                    # that never opened is invisible. Recheck every applied move.
                    original=tape[key]
                    twin=str(d)+"_"+k+"_"+arm
                    moves=actions[key]
                    _,content=replay_scene(tiles,req,k,original["cursor"],view,moves,
                                           original["receipt"],original["text"])
                    tape[twin]=dict(original,condition=arm,doc=view,stored=content,shared=key)
                    actions[twin]=moves
                else:
                    visit(actors,tiles,req,tape,actions,for_resume[d,phase],view,k,arm)
                    if arm!="own":
                        alt=str(d)+"_"+k+"_"+arm
                        t=tape[alt]["receipt"]
                        assert t["before"]==tape[key]["receipt"]["before"]
                        assert t["visible"]==tape[key]["receipt"]["visible"]
                        if arm=="deny":
                            assert not t["page_calls"] and t["first"]!=3
                        elif arm=="forced":
                            assert t["first"] in (-1,2,3)
                        elif t["appeared"]>=0:
                            assert t["appeared"]==tape[key]["receipt"]["appeared"]
                            u=t["appeared"]
                            assert np.array_equal(actions[alt][:u],actions[key][:u])
    batch=dict(config=signature(cfg),j=j,checkpoints=saved,
               segments={k:z["receipt"] for k,z in tape.items()})
    # Canonicalise cursor coordinates before the private round trip.
    for v in tape.values():
        if v["cursor"] is not None:
            v["cursor"]=[float(n) for n in v["cursor"]]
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
    print(a,i,phase,cfg["practice"],cfg["right"],cfg["confident"],cfg["added"],flush=True)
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
