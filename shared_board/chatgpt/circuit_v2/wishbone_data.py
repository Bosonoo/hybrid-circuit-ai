"""Numerical teaching and testing streams. Pixel and language weights remain frozen."""
from pathlib import Path
from time import monotonic
import itertools
import random
import os
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wishbone_cases as c
import penrest_cases as past
import penrest_cell as history
import penrestr_course as varied
import penrestr_cases as harder
from bookstand_run import open_only,w,room,r
from towline_cases import clauses


def code():
    return {k:w.digest(Path(__file__).resolve().parent/(k+".py"))for k in
            ("wishbone_data","wishbone_cases","interlude_cases","interluder_cases","interluder_course",
             "penrest_cases","penrestr_cases","penrestr_course","bookstand_cell","bookstand_run",
             "incharacter_cases","incharacter_lesson","marquee_cell","cuebook_memory","knotwork_cell",
             "knotwork_cases","towline_cases")}


def collection(seed,small):
    repeats=4 if small else c.UPDATES
    course=[]
    base=past.practice(seed)
    gen=random.Random(467853+seed)
    for epoch in range(16):
        more=list(varied.epoch(base,seed,epoch))
        gen.shuffle(more)
        course.extend(more)
        if len(course)>=c.BATCH*repeats:break
    replay=course[:c.BATCH*repeats]
    lecture=list(itertools.islice(c.practice(seed),repeats))
    out=[row for batch in lecture for row in batch]
    assert len(out)==len(replay)==repeats*c.BATCH
    visits=list(c.tests())
    earlier=[(message,label)for part in past.review(seed) for *_,message,label in part]
    earlier+=[(message,label)for _,_,label,_,message in harder.extra()]
    assert len(earlier)==2880+3888 and len(visits)==2304
    train={q[0]for lines in out for q in lines}|{q[0]for q in replay}
    assert not train.intersection(q[0]for q in earlier)
    # Only identical utterances, never histories, share a computation.
    return out,replay,visits,earlier,list(c.supplementary())


@torch.inference_mode()
def prepare(h,i,small):
    start=monotonic()
    folder=h/("v2wishbone"+str(i))
    parent=h/("v2bookstandbarebriefbase"+str(i))
    room.wait_disk(h)
    net,_,proof=open_only(parent)
    reader=net.readout.reader
    sensor=net.sensor.source
    out,replay,visits,earlier,desk=collection(i,small)
    index={}
    used=set()
    def number(x):return index.setdefault(x,len(index))
    def turn(u):
        x,op,style,values=u
        labels=[sensor.bank[v]for v in values]if values else [-1,-1,-1]
        return [number(x),op,style,*labels]
    practice=np.array([[turn(row)for row in q]for q in out],np.int32)
    echo=np.array([[number(x),y]for x,y in replay],np.int32)
    stop=len(index)
    held=np.array([[turn(row)for row in q]for _,q in visits],np.int32)
    assert held.shape==(2304,7,6)
    assert held[:,:2,0].min()>=stop
    reference=np.array([[number(x),y]for x,y in earlier],np.int32)
    assert reference[:,0].min()>=stop
    controls=np.array([turn(z)for _,z in desk],np.int32)
    turns=list(index)
    print("forms",i,small,len(turns),max(map(len,turns)),max(len(clauses(s))for s in turns),flush=True)
    channels=[]
    tokens=[]
    for j in range(0,len(turns),96):
        batch=[sensor.encode(s)for s in turns[j:j+96]]
        assert all(t is not None for t in batch),(j,[len(clauses(x))for x,t in zip(turns[j:j+96],batch)if t is None])
        x=torch.from_numpy(np.stack([z.contacts for z in batch]))
        age=torch.from_numpy(np.stack([z.lag for z in batch]))
        data=reader.gather(x,age)[1][:,1:].contiguous()
        assert data.shape==(len(batch),3,131)and torch.isfinite(data).all()
        channels.append(data.numpy())
        tokens.extend(z.pieces[2:-2]for z in batch)
    assert len(tokens)==len(turns)
    used.update(tuple(v)for v in tokens[:stop])
    check=set(held[:,:2,0].ravel())|set(reference[:,0])
    leakage=sum(tuple(tokens[k])in used for k in check)
    assert leakage==0,leakage
    activity=history.padded(tokens).numpy().astype("<i2")
    width=np.count_nonzero(activity,axis=1)
    bundle=dict(activity=activity,choice=np.concatenate(channels,axis=0),practice=practice,echo=echo,
                visits=held,reference=reference,control=controls)
    result=dict(seed=i,files=code(),alphabet=w.ALPHABET,parent=proof["policy"],reader=w.digest(parent/"restore.json"),
                test=w.stamp(visits),desk=w.stamp(desk),exposure=w.stamp(out),past=w.stamp(replay),earlier=w.stamp(earlier),
                forms=len(turns),fitted=stop,unique=len(used),shared=leakage,
                overlap=[int((held[:,j,0]<stop).sum())for j in range(7)],pieces=int(width[practice[:,:,0]].sum()),
                rehearsed=int(width[echo[:,0]].sum()),width=int(width.max()),index=w.stamp(turns),
                content={k:r.freeze(torch.from_numpy(v))for k,v in bundle.items()})
    print(i,len(used),result["overlap"],result["width"],result["pieces"],result["rehearsed"],
          round(monotonic()-start,2),flush=True)
    if small:return bundle,result
    room.wait_disk(h)
    folder.mkdir(exist_ok=True)
    f=folder/"inputs.npz"
    if not f.exists():
        with f.open("xb") as stream:np.savez(stream,**bundle)
    with np.load(f,allow_pickle=False)as saved:assert all(np.array_equal(saved[k],v)for k,v in bundle.items())
    result["binary"]=w.digest(f)
    r.keep(folder/"deck.json",result,False)
    return bundle,result


def verify(h,i):
    p=h/("v2wishbone"+str(i))
    f=p/"inputs.npz"
    check=w.read(p/"deck.json")
    assert check["seed"]==i and check["files"]==code()and w.digest(f)==check["binary"]
    with np.load(f,allow_pickle=False)as a:
        arrays={k:torch.from_numpy(v)for k,v in a.items()}
    assert {k:r.freeze(v)for k,v in arrays.items()}==check["content"]
    return arrays,check


def setup(h):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


if __name__=="__main__":
    h=Path(sys.argv[1]).resolve()
    setup(h)
    assert sys.argv[3]in ("sample","deck")
    prepare(h,int(sys.argv[2]),sys.argv[3]=="sample")
