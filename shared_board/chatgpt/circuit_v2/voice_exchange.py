"""Which internal changes carry a choice?

Repeat two original draws. Exchange only the odd rows before immediate
recall, with erase and unaltered controls. No access to previous text.
"""
from hashlib import sha256
import json
from pathlib import Path
import argparse
import sys
import time
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from afterword_run import ask
from afterword_cases import cases,SALTS,LIMITS,TEMPERATURE,stamp
import release
from book_stream import digest
import book_reply


def edit(state,other,mode):
    x,flag=state[-1]
    y,_=other[-1]
    lhs=x.view(len(x),32,192)
    rhs=y.view(len(x),32,192)
    out=lhs.clone()
    if mode=="donor":
        out[:,1::2]=rhs[:,1::2]
    elif mode=="erase":
        out[:,1::2]=0.
    elif mode=="even":
        out[:,::2]=rhs[:,::2]
    elif mode!="same":
        raise ValueError("bank")
    return state[:-1]+((out.flatten(1),flag),)


def play(model,ref):
    first,echo,_,_=zip(*(q for _,q in cases()),strict=True)
    twins=[]
    for salt,r in zip(SALTS,ref["results"],strict=True):
        answer,state=ask(model,first,None,LIMITS[0],TEMPERATURE,salt)
        assert salt==r["salt"] and answer==r["choose"]
        twins.append(state)
    records=[]
    for j,state in enumerate(twins):
        values={}
        for mode in ("same","donor","erase","even"):
            original=state[-1][0].clone()
            swapped=edit(state,twins[1-j],mode)
            assert torch.equal(state[-1][0],original)
            assert all(x is y for x,y in zip(swapped[:-1],state[:-1],strict=True))
            hits=(swapped[-1][0]!=original).sum(1).tolist()
            answers,_=ask(model,echo,swapped,LIMITS[1])
            values[mode]=dict(hits=hits,answers=answers)
            if mode=="same":
                assert answers==ref["results"][j]["echo"]
        records.append(values)
    return records


@torch.inference_mode()
def evaluate(run):
    assert re.fullmatch("(?:solo|duet|chorus)(?:wide|large)[123]",run)
    torch.set_num_threads(1)
    start=time.monotonic()
    file,=release.HOME.glob("v2workspace*/"+run+".f32")
    dest=file.with_name("exchanged_"+run+".json")
    if dest.exists():
        raise FileExistsError(run)
    source=file.with_name("afterword_"+run+".json")
    raw=source.read_bytes()
    ref=json.loads(raw)
    assert ref["packet"]==stamp() and ref["run"]==run and ref["weights"]==digest(file)
    reader=book_reply.load(release.HOME,file)
    results=play(reader,ref)
    d=dict(run=run,weights=ref["weights"],source=sha256(raw).hexdigest(),results=results,
           updates=0,device=False,seconds=time.monotonic()-start)
    temp=dest.with_suffix(".partial")
    with temp.open("x") as out:
        json.dump(d,out,allow_nan=False,separators=(",",":"))
    if dest.exists():
        raise FileExistsError("concurrent result")
    temp.rename(dest)
    print("exchanged",run,round(d["seconds"],2),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("run")
    evaluate(cli.parse_args().run)
