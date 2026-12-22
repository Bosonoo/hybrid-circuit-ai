"""GLANCEBACK. Construct one actor and its non-concurrent control arms."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import authorsdesk_build as old
import glanceback_cell as body
import underline_run as u
import autograph_course as course
from authorsdesk_build import (previous,task,book,Hand,control,policy,release,read,digest,files,
                               signature,keep,digest_array,TEMPERATURE,QUIET,MOTION)

CODE=(*old.CORE,*u.CODE,"glanceback_cell","glanceback_build","autograph_course")


def folder(h,a,i):
    return h/("v2glanceback"+a+str(i))


def practice():
    # Supervise a general response, a fact from a request, or a fact from the file.
    rows={}
    def add(s,label):
        assert rows.setdefault(s,label)==label
    for x in u.course():
        for phrase,location in zip(x["asks"],u.c.labels(x)):
            add(phrase,1+int(location>=16))
    for s,_ in task.practice():
        label=2 if s in course.WHO+course.CURRENT else 1 if s in course.JOB+course.OBJECT else 0
        add(s,label)
    assert not set(rows).intersection([*task.LATER.values(),*(q[0] for q in task.STARTS)])
    return sorted(rows.items())


def head(h,a,i,fits,correct,dim):
    home=old.folder(h,a,i)
    assert read(home/"restart.json")["result"]==digest(home/"result.json")
    word=u.folder(h,a,i,"local")
    assert read(word/"restart.json")==dict(verified=1,result=digest(word/"study.json"))
    return dict(actor=a,seed=i,parent=digest(home/"restart.json"),contacts=digest(word/"restart.json"),
        original=digest(home/"settings.json"),source=digest(word/"spell.json"),code=files(CODE),
        lock=task.lock(),practice=signature(practice()),examples=len(practice()),
        labels=[sum(b==x for _,b in practice()) for x in range(3)],weights=fits,
        matched=correct,additional=dim,bank=32*192,cut=body.CUTOFF,drive=body.PULSE,
        renderer=MOTION,quiet=QUIET,editor=task.EDITOR,limit=task.LIMIT)


def construct(h,a,i):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert old.LOCK==task.lock()
    conf=previous.spec(h,a,i)
    cfg=previous.source(h,a,i)
    reader,port,receipt=book.inherited(h,a,i,"open")
    front=previous.previous
    lib=front.library
    uroot=u.folder(h,a,i,"local")
    assert read(uroot/"restart.json")==dict(verified=1,result=digest(uroot/"study.json"))
    cfg2=read(uroot/"settings.json")
    assert cfg2==u.config(read(u.r.folder(h,a,i,"local")/"settings.json"),u.db.restart(u.revised.folder(h,a,i,"local")))
    assert receipt==cfg2["inputs"]
    auxiliary=u.r.restored(uroot,cfg2,"spell")
    mission,fit,active2=control.train(port,practice())
    polarity=lib.fit.restore(h,i,"ordered",lib.fits(h,i))
    pins=lib.Pins(reader.net.embedding.weight,port)
    author=front.Select(reader,port,pins,release.Return(auxiliary),polarity)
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
    for mode in ("own","deny","forced","preview"):
        engine=body.Desk(h,i,kind,author,contact,coeff,back["blank_slope"],current,update,mode if mode!="preview" else "own",
                         word=auxiliary,mission=mission,compare=mode=="preview")
        assert np.array_equal(engine.w,light["light"]) and engine.proof==back["hand"]
        actors[mode]=Hand(engine)
    assert all(x.net.writer.reader is reader for x in actors.values())
    # Branch controls share parameter values, never a live episode.
    assert author.field.read.__self__ is auxiliary
    meta=head(h,a,i,digest_array(mission.numpy()),fit,mission.numel())
    return meta,actors,tiles


def run(h,a,i):
    suite=construct(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    keep(p/"settings.json",suite[0])
    proof=old.compatibility(suite)
    earlier=read(old.folder(h,a,i)/"check.json")
    for x,y in zip(proof["checks"],earlier["checks"],strict=True):
        # The new internal bank changes setup. The early visible behaviour must agree.
        assert {k:v for k,v in x.items() if k!="setup"}=={k:v for k,v in y.items() if k!="setup"}
    keep(p/"check.json",proof)
    print(a,i,suite[0]["examples"],suite[0]["matched"],suite[0]["labels"],
          sum(x["equal"] for x in proof["checks"]),flush=True)


if __name__=="__main__":
    with torch.no_grad():
        run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
