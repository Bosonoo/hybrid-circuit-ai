"""FLYDESK. Reread with the actual hand, simulated pointer and visible keyboard."""
from pathlib import Path
import argparse
import time
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flydesk_cases as task
import flydesk_cell as body
import flyleafr_run as policy
import marginalia_run as previous
import turnpage_cell as release
import sightline_run as original
from daybook_cell import TEMPERATURE
from ribbon_port import initialize
from inkwell_run import perform,digest_array
import inkwellr_run as control
import afterimage_cell as sight
from inkwell_run import save,replay_existing
from notepad_desk import replay_scene,checkpoint,restore_state,fingerprint
from marginalia_run import read,store,digest,signature

SEAL="ab40020fa4a8c726f11ed245fb85b836b09968b0da38996fb2578ee1bfc7ec0e"
EDITOR=6000
LIMIT=64
CODE=tuple(dict.fromkeys(("flydesk_cases","flydesk_cell","flydesk_run","flyleafr_cell",
      "flyleaf_cell","turnpage_cell","marginaliar_release",*policy.FILES,"afterimage_cell","sightline_run","inkwellr_cell","inkwellr_run","inkwell_cases","inkwell_cell","inkwell_run","marginalia_run","marginalia_cell",
      "bookplate_cell","bookplate_run","bookplate_world","bookplate_cases","notepad_desk",
      "notepad_cases","daybook_cell","doorway_cell","doorway_world","ribbon_cell",
      "ribbon_port","ribbon_screen","keyway_world","keyway_cell","keywayr_cell",
      "selfname_cases","autograph_cases","autograph_course","autograph_play")))
PHASE=("pilot","all","restart")


class Hand(sight.Retina):
    def __init__(self,source):
        super().__init__(source,True)
        self.seed=source.seed
        self.birth=source.birth


def folder(h,a,i):
    return h/("v2flydesk"+a+str(i))


def spec(h,a,i):
    p=policy.folder(h,a,i)
    cfg=policy.config(h,a,i)
    assert cfg==read(p/"settings.json") and task.lock()==SEAL
    assert read(p/"restart.json")==policy.proof(p,read(p/"result.json"))
    assert read(p/"fit.json")["settings"]==signature(cfg)
    old=original.folder(h,a,i)
    assert (old/"restart.json").is_file()
    return dict(actor=a,seed=i,protocol=SEAL,configuration=digest(p/"settings.json"),
        evidence=digest(p/"restart.json"),source=digest(p/"fit.json"),
        baseline=digest(old/"restart.json"),age=sight.MAXAGE,additional=sight.CURRENTS,
        memory=body.TOTAL,charged=cfg["allocated"],threshold=body.THRESHOLD,
        gain=body.GAIN,temperature=TEMPERATURE,access=16,engine=str(torch.__version__),
        limits=[EDITOR,LIMIT],visits=list(task.VISITS),salt=task.SALT,
        files={k:digest(Path(__file__).with_name(k+".py")) for k in CODE})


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


def stream(i,j,d):
    return task.SALT+31*i+107*j+3079*d


def visit(actors,tiles,row,out,prefix,carry,paper,part,condition):
    actor=actors[{"deny":1,"forced":2}.get(condition,0)]
    d=row["draw"]
    key=str(d)+"_"+part+"_"+condition
    start=None if carry is None else carry[1]
    if part=="intro":
        assert carry is None and not paper
        carry=(actor.birth()._replace(rng=initialize(stream(actor.seed,row["j"],d))),None)
    snapshot=fingerprint(carry[0])
    after,doc,body,actions,receipt=perform(actor,tiles,row,part,carry,paper)
    assert snapshot==receipt["before"]==fingerprint(carry[0])
    end,checked=replay_scene(tiles,row,part,start,paper,actions,receipt,body)
    assert doc==checked and (not after or after[1]==end)
    assert key not in out
    out[key]=dict(receipt=receipt,draw=d,part=part,condition=condition,
         cursor=start,doc=paper,text=body,stored=doc)
    prefix[key]=actions
    return after,doc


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
