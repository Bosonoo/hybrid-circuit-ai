"""One real first answer, then matched responses to feedback, with no fitting."""
from pathlib import Path
from hashlib import sha256
import json
import argparse
import time
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
import filament_run as fi
from galley_run import replay,state_distance
from feedback_cases import (TRIALS,KEYS,question,inputs,LATER,ASKS,
       ARMS,BRIEF,CORE,LONG,CAP,WIDTH,FILLER,accurate,facts,messages,classify,audit)
from book_train import signature,store,digest,atomic

LOCK="1a7b6486abcaafe94f78625a9ba9b9233a958ec911f256dc5f402e80b3fe0789"
SITES=("first","immediate","later","different","earlier","neighbour")
MODES=("generate","verify")


def files():
    return {**fi.files(),**{k:digest(Path(__file__).with_name(k+".py"))
                             for k in ("feedback_cases","feedback_run")}}


def name(root,arm,i):
    return root/("v2feedback"+arm+str(i))


def config(arm,i,ref,deck):
    return dict(arm=arm,seed=i,proof=ref["settings"]["proof"],pool=ref["settings"]["settings"],
          earlier=ref["private"],engine=str(torch.__version__),files=files(),
          arms=list(ARMS),cap=CAP,layout=deck,mode="post_SPINDLE")


def save(p,data):
    if p.is_file():
        assert json.loads(p.read_bytes())==data
    else:
        store(p,data)
    return digest(p)


def flatten(state):
    return {"b%d_%d"%(i,j):v.detach().numpy() for i,p in enumerate(state)
            for j,v in enumerate(p)}


def state_id(state):
    h=sha256()
    for k,v in flatten(state).items():
        assert v.dtype==np.float32 and v.ndim==2 and v.shape[0]==12 and np.isfinite(v).all()
        h.update(k.encode())
        h.update(str(v.shape).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def bundle(path,state):
    def write(file):
        with file.open("xb") as f:
            np.savez(f,**flatten(state))
    if not path.exists():
        atomic(path,write)
    assert state_id(state)==state_id(restore(path,state))
    return digest(path)


def restore(path,schema):
    template=flatten(schema)
    with np.load(path,allow_pickle=False) as record:
        assert set(record.files)==set(template)
        bank={k:torch.from_numpy(record[k]) for k in record.files}
        assert all(v.shape==template[k].shape and v.dtype==torch.float32 for k,v in bank.items())
    return tuple(tuple(bank["b%d_%d"%(i,j)] for j in range(len(p))) for i,p in enumerate(schema))


def predict(reader,mask,state,ids):
    out,new=reader.net(torch.tensor(ids,dtype=torch.long),state)
    return fi.decode_batch(reader,(out[:,-1],new),mask,None,CAP,True)


def ask(reader,mask,state,q):
    return predict(reader,mask,state,[[1,*reader.tokens(q),3,2]]*12)


def delayed(reader,mask,state,k,form):
    _,next_state=fi.contacts(reader,[1,*reader.tokens(LATER),3],state)
    return ask(reader,mask,next_state,question(k,form))


def opening(reader,mask,batch,k,form,state,old):
    # All model outputs are fixed before looking at answers.
    actual,post=ask(reader,mask,state,question(k,form))
    assert actual==[v["greedy"] for v in old]
    neighbour=KEYS[(KEYS.index(k)+1)%len(KEYS)]
    copy=replay(post)
    nearby,_=ask(reader,mask,copy,question(neighbour,0))
    assert state_distance(post,copy)==0.
    return post,actual,neighbour,nearby


def evaluate(reader,mask,case,k,form,post,actual,neighbour,arm,path):
    seq=messages(reader.tokens,case,k,form,actual,arm)
    delay=len(seq[0])
    feedback=signature(seq)
    before=state_id(post)
    retry,s=predict(reader,mask,post,seq)
    assert state_id(post)==before
    frozen=state_id(s)
    snapshot=bundle(path,s) if path else ""
    new=replay(s)
    assert state_id(new)==frozen and state_distance(new,s)==0.
    late,done=delayed(reader,mask,new,k,form)
    different,_=ask(reader,mask,s,ASKS[k])
    other,_=ask(reader,mask,s,question(neighbour,0))
    assert state_id(s)==frozen and state_id(new)==frozen
    return dict(ids=feedback,contacts=delay,start=before,after=frozen,stored=snapshot,
                later_state=state_id(done),later_proof=signature(late),
                immediate=retry,later=late,different=different,neighbour=other)


def key(d,k,status,form):
    return d+"_"+k+"_"+status+str(form)


def initial(reader,batch):
    _,s=reader.advance([[0,1,*reader.tokens(v["text"]),3] for v in batch])
    _,u=fi.contacts(reader,[1,*reader.tokens(FILLER),3],s)
    return s,u


def hearing(data,arm,actual,earlier):
    z=data[arm]
    return {**{k:z[k] for k in SITES if k not in ("first","earlier")}, "first":actual,"earlier":earlier}


def scores(batch,k,arm,vals):
    nxt=KEYS[(KEYS.index(k)+1)%len(KEYS)]
    rows=[]
    for j,case in enumerate(batch):
        item=case["expected"]
        foil=batch[j^1]["expected"]
        second=facts(case)[nxt]
        target,opp=(foil,item) if arm=="change" else (item,foil)
        z={s:v[j] for s,v in vals.items()}
        out={"class":classify(item,z["first"])}
        for point in SITES:
            truth={"first":item,"earlier":second,"neighbour":second}.get(point,target)
            reply=z[point]
            out[point]=int(accurate(truth,reply))
            out[point+"_literal"]=int(reply["reason"]=="end" and reply["text"]==truth)
            out[point+"_timeout"]=int(reply["reason"]=="limit")
            out[point+"_mask"]=reply["blocked"]
            out[point+"_pieces"]=len(reply["ids"])
            if point in ("immediate","later","different"):
                out[point+"_opposite"]=int(accurate(opp,reply))
                out[point+"_supplied"]=int(accurate(foil,reply))
        out["rescued"]=out["immediate"]*(1-out["first"])
        out["spoiled"]=out["first"]*(1-out["immediate"])
        out["collateral"]=out["earlier"]*(1-out["neighbour"])
        out["durable"]=out["immediate"]*out["later"]*out["different"]
        out["complete"]=out["durable"]*out["neighbour"]
        out["recovered"]=out["complete"]*(1-out["first"])
        rows.append(out)
    return rows


def block(dir,reader,mask,cfg,batch,k,d,form,stage,start,ref):
    p=dir/(key(d,k,stage,form)+".json")
    if p.exists():
        record=json.loads(p.read_bytes())
        assert record["settings"]==cfg and digest(p.with_suffix(".private"))==record["raw"]
        return digest(p)
    when=time.monotonic()
    post,actual,nxt,earlier=opening(reader,mask,batch,k,form,start,
                                  ref[d+"_"+k+str(form)+"_"+stage])
    heads=state_id(post)
    archive=dict(first=actual,earlier=earlier)
    partial={}
    for arm in ARMS:
        q=dir/(p.stem+"_"+arm+".npz") if stage=="user" and form==0 else None
        outcome=evaluate(reader,mask,batch,k,form,post,actual,nxt,arm,q)
        archive[arm]=outcome
        partial[arm]={j:x for j,x in outcome.items() if j not in SITES}
        assert outcome["start"]==heads
        partial[arm]["scores"]=scores(batch,k,arm,hearing(archive,arm,actual,earlier))
    for cohort in (BRIEF,LONG):
        assert len({partial[arm]["contacts"] for arm in cohort})==1
    assert partial["same"]["contacts"]-partial["short"]["contacts"]==WIDTH
    receipt=fi.write_private(p.with_suffix(".private"),archive)
    store(p,dict(settings=cfg,raw=receipt,after=heads,details=partial,seconds=time.monotonic()-when))
    print(p.stem,round(time.monotonic()-when,2),flush=True)
    return digest(p)


def paths():
    # Short interrupted branches reach the restart test first.
    for d in fi.DECKS:
        for k in KEYS:
            for stage in ("user","now"):
                for form in (0,1):
                    yield d,k,stage,form


def run(root,arm,i):
    reader,port,proof,pool,ref,meta=fi.load(root,arm,i)
    destination=name(root,arm,i)
    destination.mkdir(exist_ok=True)
    audit0=json.loads(json.dumps(audit(reader.tokens,pool,reader.codec)))
    assert audit0["layout"]==LOCK
    cfg=config(arm,i,meta,audit0)
    save(destination/"settings.json",cfg)
    marker=signature(cfg)
    bundles={}
    for d,k,status,form in paths():
        if status=="user" and not form:
            batch=inputs(pool,d,k)
            s,u=initial(reader,batch)
        label=key(d,k,status,form)
        bundles[label]=block(destination,reader,port.mask,marker,batch,k,d,form,status,
                               u if status=="user" else s,ref)
    save(destination/"result.json",dict(settings=marker,trials=bundles))


def verify(root,arm,i):
    # A separate interpreter uses weights and numeric post-retry tensors only.
    # No answer text or initial story is opened by the new process.
    t=time.monotonic()
    p=name(root,arm,i)
    cfg=json.loads((p/"settings.json").read_bytes())
    note=json.loads((p/"result.json").read_bytes())
    assert cfg["files"]==files() and signature(cfg)==note["settings"]
    reader,port,proof=fi.prepared(root,arm[4:]+str(i),arm[:4])
    assert proof==cfg["proof"]
    schema=reader.net.initial(12)
    rows={}
    for d,k,status,form in paths():
        if status!="user" or form:
            continue
        tag=key(d,k,status,form)
        part=p/(tag+".json")
        assert note["trials"][tag]==digest(part)
        details=json.loads(part.read_bytes())["details"]
        rows[tag]={}
        for trial in ARMS:
            target=details[trial]
            file=p/(tag+"_"+trial+".npz")
            assert digest(file)==target["stored"]
            after=restore(file,schema)
            assert state_id(after)==target["after"]
            replies,done=delayed(reader,port.mask,after,k,form)
            data=[signature(replies),state_id(done)]
            assert data==[target["later_proof"],target["later_state"]]
            rows[tag][trial]=data
    assert len(rows)==6
    doc=dict(result=digest(p/"result.json"),rows=rows)
    file=p/"restart.json"
    save(file,doc)
    print("Resumed",arm,i,len(rows)*len(ARMS)*12,round(time.monotonic()-t,1),digest(file))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=TRIALS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("phase",choices=MODES)
    args=cli.parse_args()
    with torch.inference_mode():
        (run if args.phase=="generate" else verify)(args.root,args.arm,args.seed)
