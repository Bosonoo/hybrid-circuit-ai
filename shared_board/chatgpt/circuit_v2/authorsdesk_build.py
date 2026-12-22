"""One SCRIPTORIUM writer inside the inherited CARRYONR desk. Local CPU only."""
from pathlib import Path
import sys
import json
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carryonr_run as previous
import scriptorium_play as book
import authorsdesk_cases as task
from carryonr_run import read,store,digest,signature,body,release,control,policy,Hand,digest_array
from daybook_cell import TEMPERATURE,sample
from flydesk_cell import visible
from ribbon_port import initialize
from notepad_desk import MOTION,QUIET
from bookplate_run import atomic

LOCK="9e0a9d025f251111a371b1f3dd6c4d24d088babd8cfc5c0d54f4a7ce253db565"
CORE=(*previous.CODE,"scriptorium_fit","scriptorium_play","scriptorium_cell","scriptorium_cases",
      "midstream_cases","authorsdesk_build","authorsdesk_cases")


def folder(h,a,i):
    return h/("v2authorsdesk"+a+str(i))


def files(names):
    return {k:digest(Path(__file__).with_name(k+".py")) for k in names}


def keep(path,x):
    if not path.is_file():
        store(path,x)
    assert read(path)==x,path.name
    return digest(path)


def construct(h,a,i):
    assert task.lock()==LOCK and TEMPERATURE==.60
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    # Verify all parents before use. No old language network is kept in the desk.
    conf=previous.spec(h,a,i)
    cfg=previous.source(h,a,i)
    reader,port,receipt=book.inherited(h,a,i,"open")
    front=previous.previous
    lib=front.library
    auxiliary=lib.restore(h,a,i,"mixed")
    old=lib.fit.restore(h,i,"ordered",lib.fits(h,i))
    pins=lib.Pins(reader.net.embedding.weight,port)
    author=front.Select(reader,port,pins,release.Return(auxiliary),old)
    light,source=lib.load(h/"v2keywaylens","lines")
    tiles,stamp=lib.atlas(h)
    contact,correct,active=control.train(port,task.practice())
    back=read(control.folder(h,a,i)/"settings.json")
    assert back["pins"]==digest_array(contact.numpy())==cfg["pins"]
    coeff=read(front.folder(h,a,i)/"fit.json")["weights"]["learned"]
    arms=read(policy.folder(h,a,i)/"fit.json")["weights"]
    current=arms["frozen"]["early"]
    update=arms["charge"]["ordered"]
    assert len(current)==16 and cfg["added"]==contact.numel()
    kind="gru" if a=="bareequalres" else "rc"
    actors={}
    for mode in ("own","deny","forced"):
        engine=body.Desk(h,i,kind,author,contact,coeff,back["blank_slope"],current,update,mode)
        assert np.array_equal(engine.w,light["light"]) and engine.proof==back["hand"]
        actors[mode]=Hand(engine)
    assert all(x.net.writer.reader is reader for x in actors.values())
    # Branch controls share parameter values, never a live episode.
    meta=dict(actor=a,seed=i,lock=LOCK,writer=receipt,reader="open",hand=conf["hand"],
          previous=signature(conf),temperature=TEMPERATURE,route_weights=cfg["pins"],
          route_size=contact.numel(),tiles=stamp,route_correct=int(correct),optics=source["weights"],
          editor=task.EDITOR,limit=task.LIMIT,motion=MOTION,quiet=QUIET,
          engine=str(torch.__version__),files=files(CORE))
    return meta,actors,tiles


def direct(actor,prompt,rng,limit):
    """Examiner only. No simulator, routing, key events, file or answer sources."""
    reader=actor.net.writer.reader
    _,s=reader.net(torch.tensor([[0]]))
    scores,state=reader.advance([[1,*reader.tokens(prompt),3,2]],s)
    tokens=[]
    seen=[]
    for _ in range(limit):
        k,rng=sample(scores[0],rng,actor.port.mask)
        tokens.append(k)
        if k==3:
            break
        seen.append(visible(actor.port,k))
        y,state=reader.net(torch.tensor([[k]]),state)
        scores=y[:,-1]
    return tokens,"".join(seen)


def compatibility(suite):
    from notepad_desk import Reading,scene,travel
    meta,actors,tiles=suite
    actor=actors["own"]
    checks=[]
    for j in range(5):
        row=task.row(j,0)
        initial=actor.birth()._replace(rng=initialize(task.stream(meta["seed"],j,0)))
        world=Reading(tiles,scene(row,"intro"),row["intro"],"")
        record,actions,_,entry=travel(world,actor,initial)
        assert record["owner"] and record["restored"]==10
        # Check the first sampled proposal in every launched editor, including a wrong one.
        ref,letters=direct(actor,row["intro"],initial.rng,12)
        n=0
        if entry is not None:
            st=entry
            assert record["page_calls"]==0
            for t in ref:
                assert t==st.pending
                n+=1
                if t==3 or n==len(ref):
                    break
                y,s=actor.net(torch.tensor([[t]]),st.language)
                st=actor.desk.propose(st._replace(language=s),y[0,-1])
        checks.append(dict(j=j,restored=record["restored"],owner=record["owner"],
            opened=record["opened"],choice=record["choice"],presses=record["raw"],
            words=len(task.clean(letters)),equal=n,ref=len(ref),history=signature(ref),
            setup=record["access"],screen=record["visible"]))
    return dict(config=signature(meta),checks=checks)


def check(h,a,i):
    suite=construct(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    keep(p/"settings.json",suite[0])
    proof=compatibility(suite)
    keep(p/"check.json",proof)
    print(a,i,proof["config"],[(t["opened"],t["choice"],t["equal"]) for t in proof["checks"]],flush=True)
    assert sum(t["equal"] for t in proof["checks"])>=12


if __name__=="__main__":
    with torch.no_grad():
        check(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
