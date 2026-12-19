"""Replaying and perturbing a stateful link task with no supplied answer."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import book_reply
from book_stream import digest
from crossbar_cases import proof,cases
from fireside_run import serialize,restore,check_record
import release

LIMIT=16
FROZEN="3718b553dd6d87c6ff0c97d91094491f775baebfa32750d5a8e4ddf176b75100"
MODES=("full","single","removed")


def begin(reader,items):
    # Split only at the final question. Use the exact tokenization of
    # the whole message, including the whitespace between its parts.
    starts=[]
    rest=[]
    for d in items:
        prefix=d["one"].removesuffix(" "+d["question"])
        assert prefix!=d["one"]
        a=reader.tokens(prefix)
        b=reader.tokens(d["one"])
        assert b[:len(a)]==a
        starts.append([0,1,*a])
        rest.append(b[len(a):]+[3,2])
        assert starts[-1]+rest[-1]==reader.prompt([("user",d["one"])])
    _,bank=reader.advance(starts)
    return bank,rest


def say(reader,items,field,prev):
    ids=[([0] if prev is None else [])+[1,*reader.tokens(d[field]),3,2] for d in items]
    return reader.generate(ids,prev,limit=LIMIT)


@torch.inference_mode()
def block(reader,items,mode):
    assert mode in MODES
    if mode!="full":
        assert hasattr(reader.net,"cycles")
    use=hasattr(reader.net,"cycles")
    if use:
        reader.net.cycles=1 if mode=="single" else 4
        reader.net.disconnected=False
    # No decoding constraint or answer word voting.
    reader.decode=lambda ids:ids
    first,question=begin(reader,items)
    if use:
        reader.net.disconnected=mode=="removed"
    one,_=reader.generate(question,first,limit=LIMIT)
    if use:
        reader.net.disconnected=False
    receipt,s=say(reader,items,"map",None)
    delay,s=say(reader,items,"second",s)
    packed=serialize(s)
    back=restore(packed,reader.net.initial(len(items)))
    gap=check_record(s,back)
    if use:
        reader.net.disconnected=mode=="removed"
    continuous,t=say(reader,items,"question",s)
    resumed,u=say(reader,items,"question",back)
    stats=dict(size=len(items),bytes=len(packed),hash=sha256(packed).hexdigest(),
               max_before=gap,max_after=check_record(t,u),
               changed=sum(a!=b for a,b in zip(continuous,resumed,strict=True)))
    if use:
        reader.net.disconnected=False
        reader.net.cycles=4
    return [dict(zip(("one","receipt","second","return"),a,strict=True))
            for a in zip(one,receipt,delay,resumed,strict=True)],stats


def evaluate(run,mode):
    assert re.fullmatch("(stock|parallel|crossbar)wide[123]",run)
    if run.startswith("stock"):
        assert mode=="full"
    torch.set_num_threads(1)
    src,=release.HOME.glob("v2workspace*/"+run+".f32")
    dest=src.with_name("paths_"+mode+"_"+run+".json")
    if dest.exists():
        raise FileExistsError("result present")
    start=time.monotonic()
    assert proof()==FROZEN
    reader=book_reply.load(release.HOME,src)
    data=list(cases())
    rows=[]
    proofs=[]
    for i in range(0,len(data),32):
        answers,history=block(reader,data[i:i+32],mode)
        rows+=answers
        proofs.append(history)
        if i%128==96:
            print(run,mode,len(rows),round(time.monotonic()-start,3),flush=True)
    doc=dict(run=run,mode=mode,cases=FROZEN,weights=digest(src),updates=0,device=False,
             limit=LIMIT,seconds=time.monotonic()-start,results=rows,proofs=proofs)
    tmp=dest.with_suffix(".partial")
    with tmp.open("x",encoding="utf8") as f:
        json.dump(doc,f,separators=(",",":"),allow_nan=False)
    tmp.rename(dest)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run")
    cli.add_argument("condition",choices=MODES)
    cmd=cli.parse_args()
    evaluate(cmd.run,cmd.condition)
