"""R3OPTIC. Replay real fitted hands on CPU and time single picture activation."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time
import torch
from torch.nn import functional as F
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from sheet import SameHand,CODE,cache,activate,encode,decode,compact,patterns,addresses,SIDE
from return_test import TAGS,load,modelsum,make,OUT,SALTS,LIMIT,DONE,codes
from mep_fit import store

STYLES=("open","box","mixed","detail")
FRESH=(113081,721061)
PANELS=[(s,k) for s in SALTS for k in STYLES]+[(s,k) for s in FRESH for k in (*STYLES,"blur","empty")]
MODES=("dense","table","packed","tile","encode","decode")


def output(model,state):
    history=[]
    for t in range(LIMIT):
        code,state=model.step(state)
        history.append(code)
        if t%16==15 and not state.running.any():
            break
    return codes(F.pad(torch.stack(history,1),(0,LIMIT-len(history)),value=DONE))


def same(net,tab,world):
    x,p=world.sensor,world.pen
    messages=[encode(a) for a in x.numpy()]
    restored=torch.from_numpy(np.stack([decode(a) for a in messages])).float()
    assert torch.equal(x,restored)
    original=net.activate(x,p)
    short=compact(net,tab,x,p)
    error=[float((a.float()-b.float()).abs().max()) for a,b in zip(original,short,strict=True)]
    assert np.isfinite(error).all()
    # Both are actually rolled out even when the state is bit identical.
    return dict(proof=world.evidence(),dense=output(net,original),tile=output(net,short),
                error=error,lengths=list(map(len,messages)),
                state=sum(t[0].numel()*t.element_size() for t in original))


def timing(net,tab,images,positions,seed):
    # Single-image latency from a float32 plane already in memory.
    # Build the 512-entry table once. Time four end-to-end paths plus
    # each side of the codec. Randomize order within the same picture.
    rng=np.random.default_rng(916311+seed)
    idx=rng.permutation(len(images))
    measures=[]
    gc.collect()
    gc.disable()
    try:
        for j,k in enumerate(np.r_[idx[:24],idx]):
            x=images[k:k+1]
            p=positions[k:k+1]
            msg=encode(x[0].numpy())
            taps=dict(dense=lambda:net.activate(x,p),
                      table=lambda:activate(net,tab,x.numpy().astype(np.uint8),p),
                      packed=lambda:compact(net,tab,x,p,False),
                      tile=lambda:compact(net,tab,x,p,True),
                      encode=lambda:encode(x[0].numpy()),decode=lambda:decode(msg))
            values={}
            for m in rng.permutation(MODES):
                call=taps[m]
                start=time.perf_counter_ns()
                result=call()
                values[m]=time.perf_counter_ns()-start
                del result
            if j>=24:
                measures.append([int(k),*(values[q] for q in MODES)])
    finally:
        gc.enable()
    return measures


@torch.inference_mode()
def examine(tag):
    t=int(time.time())
    model=load(tag,"cpu",SameHand)
    proof=modelsum(model)
    begin=time.perf_counter_ns()
    table=cache(model)
    duration=time.perf_counter_ns()-begin
    assert table.shape==(512,2)
    rows=[]
    images=[]
    pen=[]
    for s,k in PANELS:
        batch=make(s,k)
        rows.append(dict(salt=s,style=k,**same(model,table,batch)))
        if s in SALTS:
            images.append(batch.sensor)
            pen.append(batch.pen)
        print(tag,s,k,int(time.time())-t,flush=True)
    time_ns=timing(model,table,torch.cat(images),torch.cat(pen),int(tag[-1]))
    assert proof==modelsum(model)
    store(OUT/CODE/(tag+"_test.json"),dict(tag=tag,model=proof,started=t,ended=int(time.time()),
            bytes=table.numel()*table.element_size(),build_ns=duration,panels=rows,
            benchmark_ns=time_ns,order=list(MODES)))


def unit():
    rng=np.random.default_rng(45211)
    checker=np.indices((48,48)).sum(0)%2
    single=np.stack([np.zeros_like(checker),np.ones_like(checker),checker,
                     rng.random((48,48)),(rng.random((48,48))<.02)]).astype(np.float32)
    for x in single:
        for mode in [False,True]:
            buf=encode(x,mode)
            assert np.array_equal(decode(buf),x)
            for broken in (buf[1:],buf+b"0",buf[:-1],b"Z"+buf[1:]):
                try:
                    decode(broken)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Unexpected read of modified length or type")
    assert len(encode(single[2]))==289
    f=np.zeros((512,48,48),np.uint8)
    f[:,:3,:3]=patterns().numpy().astype(np.uint8).reshape(-1,3,3)
    assert np.array_equal(addresses(f)[:,1,1],np.arange(512))
    print("All binary addresses, tile types and fallback lengths checked")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--jobs",nargs="+",choices=TAGS)
    torch.set_num_threads(1)
    unit()
    for tag in parser.parse_args().jobs or ():
        examine(tag)
