"""FOLDBACK examiner. No chooser, candidate list, hidden label or desktop calls."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_train import digest,store
from longview_run import (prepared,plan,noises,turn,fingerprint,decode_batch,
                          LIMIT,assessment,TEMP,CAP)
from foldback_cases import (EVENTS,SOURCES,LABELS,SALT,ASK,SIZE,QUESTIONS,scenes,
                            pages,assess,compare,BODY,COURSES)
from bookplate_world import Reading
from bookplate_cell import read_page
from bookplate_cases import encounter,HEIGHT,WIDTH
from keyway_world import atlas
from postmark_mount import load


def observation(weights,bank,j,page):
    """Only pixels of the displayed *whole* excerpt are transduced."""
    assert SIZE==WIDTH*HEIGHT
    case=encounter(j)
    viewer=Reading(bank,case,"Look at the file.",page)
    viewer.x,viewer.y=viewer.tiles[viewer.labels.index(2)]
    viewer.step(np.array([0.,0.,1.]))
    viewer.step(np.zeros(3))
    assert viewer.viewing and viewer.visits==1 and not viewer.down
    return read_page(weights,viewer.frame())


def stimulus(weights,bank,port,inputs):
    cues,observed=[],[]
    for j,page in enumerate(inputs):
        measured=observation(weights,bank,j,page)
        ids=port.encode(measured) if measured is not None else []
        cues.append([2,*ids,3])
        observed.append(dict(j=j,valid=int(measured is not None),
                             exact=int(measured is not None and
                              measured.tolist()==[ord(s)-32 for s in page]),pieces=len(ids)))
    return cues,observed


def recover(root,arm,i,phase,orig,light,letters):
    source=root/("v2longview"+phase+arm+str(i))
    cfg=source/"settings.json"
    doc=source/"untouched.json"
    ref=json.loads(doc.read_bytes())
    assert json.loads(cfg.read_bytes())==plan(arm,i,phase,orig)
    assert ref["config"]==digest(cfg) and ref["sha256"]==digest(source/"untouched.private")
    rows=json.loads((source/"untouched.private").read_bytes())
    assert len(rows)==12 and ref["rows"]==assessment("untouched",rows)
    code=("foldback_run","foldback_cases","bookplate_world","bookplate_cell","bookplate_cases",
          "keyway_world","keyway_cell","postmark_mount","doorway_world","ribbon_world","ribbon_port")
    setup=dict(arm=arm,seed=i,phase=phase,parent=digest(cfg),benchmark=digest(doc),lens=light,
               atlas=letters,outputs=ref["sha256"],checkpoint=orig["sha256"],sources=list(SOURCES),
               events=list(EVENTS),salt=SALT,asks=list(ASK),prop=QUESTIONS[2],name=QUESTIONS[3],
               width=SIZE,temperature=TEMP,limit=LIMIT,cap=CAP,
               code={k:digest(Path(__file__).with_name(k+".py")) for k in code})
    return rows,setup


def to_ack(reader,mask,rng,refs):
    inputs=list(scenes())
    start=reader.advance([[0,1,*reader.tokens(d["long"]),3,2] for d in inputs])
    drafts,s=decode_batch(reader,start,mask,rng,LIMIT,False)
    assert drafts==[r["draft"] for r in refs]
    after=fingerprint(s)
    for k,name in enumerate(("item","job")):
        a,s=turn(reader,mask,[QUESTIONS[k]]*12,rng,s)
        assert a==[r[name] for r in refs]
    original=fingerprint(s)
    branches={}
    for history in EVENTS:
        a,state=turn(reader,mask,[d[history] for d in inputs],rng,s)
        assert a==[r[history+"_ack"] for r in refs] and fingerprint(s)==original
        branches[history]=state
    return after,branches


def respond(reader,port,rng,initial,signals):
    s=reader.advance(signals,initial)[1] if signals is not None else initial
    before=fingerprint(s)
    # All text replies are greedy. The first two are consecutive on the
    # original trajectory. Each paper question starts before the prop query.
    r={}
    r["prop"],p=turn(reader,port.mask,[QUESTIONS[2]]*12,rng,s)
    r["name"],t=turn(reader,port.mask,[QUESTIONS[3]]*12,rng,p)
    r["first"],f=turn(reader,port.mask,[ASK[0]]*12,rng,s)
    r["visible"],v=turn(reader,port.mask,[ASK[1]]*12,rng,s)
    assert fingerprint(s)==before and tuple(r)==LABELS
    return r,[before,fingerprint(p),fingerprint(t),fingerprint(f),fingerprint(v)]


def observe(reader,port,rng,refs,states,weights,bank):
    all_rows=[]
    results={}
    answers={}
    optics=[]
    starts={k:fingerprint(v) for k,v in states.items()}
    for method in SOURCES:
        cues=None
        if method!="direct":
            cues,readings=stimulus(weights,bank,port,pages(refs,method))
            optics.extend(dict(source=method,**x) for x in readings)
        for h in EVENTS:
            r,summary=respond(reader,port,rng,states[h],cues)
            assert starts[h]==fingerprint(states[h])
            if method=="direct":
                for k in ("prop","name"):
                    assert r[k]==[x[h+"_"+k] for x in refs]
            key=h+"_"+method
            results[key]=summary
            answers[key]=r
            all_rows.extend(assess(refs,r,method,h))
    return dict(lights=optics,states=results,rows=all_rows,summary=compare(all_rows)),answers


def private(path,data):
    out=json.dumps(data,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()
    if path.exists():
        assert path.read_bytes()==out
    else:
        with path.open("xb") as f:
            f.write(out)


@torch.inference_mode()
def run(root,arm,i,phase,restart):
    now=time.monotonic()
    reader,port,info=prepared(root,arm,i,phase)
    weights,record=load(root/"v2keywaylens","lines")
    bank,stamp=atlas(root)
    refs,setup=recover(root,arm,i,phase,info,record["weights"],stamp)
    folder=root/("v2foldback"+phase+arm+str(i))
    folder.mkdir(exist_ok=True)
    checkpoint=folder/"paused.pt"
    receipt=folder/"pause.json"
    config=folder/"settings.json"
    dest=folder/"result.json"
    replayed=folder/"restart.json"
    text=folder/"replies.private"
    rng=noises(i)
    if not config.exists() and not restart:
        store(config,setup)
    assert json.loads(config.read_bytes())==setup
    sig=digest(config)
    if not receipt.exists() and not restart:
        assert not checkpoint.exists()
        drafted,states=to_ack(reader,port.mask,rng,refs)
        with checkpoint.open("xb") as f:
            torch.save(states,f)
        store(receipt,dict(config=sig,sha256=digest(checkpoint),drafted=drafted,
                           starts={k:fingerprint(v) for k,v in states.items()}))
        print(phase,arm,i,"verified draft, questions, real and hypothetical changes",flush=True)
    else:
        states=None
    seal=json.loads(receipt.read_bytes())
    assert seal["config"]==sig and seal["sha256"]==digest(checkpoint)
    if states is None:
        states=torch.load(checkpoint,map_location="cpu",weights_only=True)
    assert tuple(states)==EVENTS and seal["starts"]=={k:fingerprint(v) for k,v in states.items()}
    evidence,replies=observe(reader,port,rng,refs,states,weights["light"],bank)
    if restart:
        assert text.is_file() and dest.is_file()
    private(text,replies)
    doc=dict(config=sig,snapshot=digest(receipt),sha256=digest(text),**evidence)
    if not dest.exists() and not restart:
        store(dest,dict(seconds=time.monotonic()-now,**doc))
    prior=json.loads(dest.read_bytes())
    assert prior.pop("seconds")>=0
    assert prior==doc
    if restart:
        good=dict(config=sig,result=digest(dest),branches=len(replies)*12,
                  generated=sum(len(z) for r in replies.values() for z in r.values()),
                  checked=sum(len(v) for v in doc["states"].values()))
        if not replayed.exists():
            store(replayed,good)
        assert json.loads(replayed.read_bytes())==good
    print(phase,arm,i,"restart" if restart else "first",doc["summary"]["verdict"],
          sum(x["exact"] for x in doc["lights"]),round(time.monotonic()-now,2),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=BODY)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("phase",choices=COURSES)
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))
