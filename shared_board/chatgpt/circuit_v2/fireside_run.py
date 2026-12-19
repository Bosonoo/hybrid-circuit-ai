"""Evaluate new direct conversations without a teacher or external memory."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
import book_reply
from book_stream import digest
from fireside_cases import visits,stamp
import release


def serialize(state):
    out=BytesIO()
    fields={"v%d_%d"%(i,j):x.detach().cpu().contiguous().numpy()
            for i,layer in enumerate(state) for j,x in enumerate(layer)}
    assert all(v.ndim==2 and v.dtype==np.float32 and np.isfinite(v).all() for v in fields.values())
    np.savez(out,**fields)
    return out.getvalue()


def restore(packet,specimen):
    with np.load(BytesIO(packet),allow_pickle=False) as a:
        assert len(a.files)==sum(map(len,specimen))
        def at(i,j,like):
            x=torch.from_numpy(a["v%d_%d"%(i,j)].copy())
            assert x.shape==like.shape and x.dtype==like.dtype and torch.isfinite(x).all()
            return x
        return tuple(tuple(at(i,j,x) for j,x in enumerate(row)) for i,row in enumerate(specimen))


def check_record(state,other):
    return max(float((a-b).abs().max().item()) for t,u in zip(state,other,strict=True)
               for a,b in zip(t,u,strict=True))


def feed(reader,texts,previous):
    rows=[([0] if previous is None else [])+[1,*reader.tokens(s),3,2] for s in texts]
    reader.decode=lambda ids:ids
    return reader.generate(rows,previous,limit=192)


@torch.inference_mode()
def conversation(reader,reopen,questions):
    state=None
    messages=[]
    resume=None
    for j,row in enumerate(zip(*questions,strict=True)):
        assert j<6 and all(isinstance(q,str) for q in row)
        if j==3:
            snapshot=serialize(state)
            twin=reopen()
            other=restore(snapshot,twin.net.initial(len(questions)))
            gap=check_record(state,other)
        answers,state=feed(reader,row,state)
        if j==3:
            replies,later=feed(twin,row,other)
            resume=dict(hash=sha256(snapshot).hexdigest(),bytes=len(snapshot),initial=gap,
                        final=check_record(later,state),mismatch=sum(x!=y for x,y in zip(answers,replies,strict=True)))
            del twin,later,other
        messages.append(answers)
    assert len(messages)==6 and resume is not None
    return list(map(list,zip(*messages,strict=True))),resume


def evaluate(run):
    assert re.fullmatch("[a-z]+(?:base|wide|large)[123]",run)
    torch.set_num_threads(1)
    begin=time.monotonic()
    file,=release.HOME.glob("v2workspace*/"+run+".f32")
    dest=file.with_name("fireside_"+run+".json")
    if dest.exists():
        raise FileExistsError("already scored")
    def load():
        return book_reply.load(release.HOME,file)
    questions=[[text for text,_ in turns] for f,i,turns in visits()]
    results,replay=conversation(load(),load,questions)
    elapsed=time.monotonic()-begin
    if elapsed>600:
        raise TimeoutError("conversation test")
    obj=dict(run=run,packet=stamp(),weights=digest(file),rows=results,restart=replay,
             seconds=elapsed,updates=0,device=False)
    tmp=dest.with_suffix(".partial")
    with tmp.open("x",encoding="utf8") as fout:
        json.dump(obj,fout,separators=(",",":"),allow_nan=False)
    if dest.exists():
        raise FileExistsError("concurrent measurement")
    tmp.rename(dest)
    print(run,len(results),replay["mismatch"],round(elapsed,3),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run")
    evaluate(parser.parse_args().run)
