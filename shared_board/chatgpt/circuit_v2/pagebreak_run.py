"""PAGEBREAK. The same simulated editor and owner. Only the visible word-end release changes.

Visit, repeat and intervention logic copied unchanged from sightline_run.
"""
from pathlib import Path
import argparse
import time
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sightline_run as parent
from sightline_run import (task,visit,save,replay_existing,replay_scene,checkpoint,restore_state,
                           fingerprint,read,store,digest,signature,PHASE)
from marginaliar_release import Release,RELEASE


class Return(Release):
    """On an empty page keep the inactive voltage identical as well as the output."""
    def attend(self,bank,cue):
        seen=self.read(bank,cue)
        active=bank.flatten(1).ne(0.).any(-1) & seen.level.gt(0.)
        updated=torch.where(active,torch.full_like(seen.release,RELEASE),seen.release)
        assert updated.shape==seen.release.shape
        return seen._replace(release=updated)


def folder(h,a,i):
    return h/("v2pagebreak"+a+str(i))


def spec(h,a,i):
    cfg=parent.spec(h,a,i)
    p=parent.folder(h,a,i)
    loaded=read(p/"settings.json")
    assert all(loaded[n]==v for n,v in cfg.items())
    hashes=[digest(p/("pair"+str(j)+".json")) for j in task.VISITS]
    for mode in ("result","restart"):
        assert read(p/(mode+".json"))==dict(config=digest(p/"settings.json"),checks=hashes,
                                           restored=int(mode=="restart"))
    assert RELEASE==40.
    files=dict(cfg["files"])
    for f in ("pagebreak_run","marginaliar_release"):
        files[f]=digest(Path(__file__).with_name(f+".py"))
    return dict(cfg,files=files,release=RELEASE,extra_coefficients=0,
            menu=digest(p/"settings.json"),menu_restart=digest(p/"restart.json"))


def construct(h,a,i):
    c,actors,tiles=parent.construct(h,a,i)
    assert c==read(parent.folder(h,a,i)/"settings.json")
    c.update(spec(h,a,i))
    assert actors[0].net.writer is actors[1].net.writer
    author=actors[0].net.writer
    author.field=Return(author.field)
    return c,actors,tiles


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
                view={"own":doc,"deny":doc,"blank":"","swap":sheets[1-d]}[arm]
                key=str(d)+"_"+k+"_own"
                if arm!="own" and tape[key]["receipt"]["first"]!=3:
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
