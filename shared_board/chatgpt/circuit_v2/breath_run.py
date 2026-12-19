"""Matched-prefix assay. No sampling and no training."""
import argparse
import json
from pathlib import Path
import re
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn.functional import linear
import book_reply
from book_stream import digest
from breath_cases import PANELS,FROZEN,cases,mark
import release


def measures(logits):
    """Short versus long. Other controls remain in the denominator."""
    assert logits.ndim==2 and logits.size(0)==7
    assert torch.isfinite(logits).all()
    gap=(logits[0]-logits[-1]).abs().max().item()
    assert gap<1e-4
    z=logits[:-1].double()
    p=z.softmax(-1)
    other=torch.cat((z[:,:3],z[:,4:]),1)
    odds=z[:,3]-other.logsumexp(-1)
    out=[]
    for j,kind in enumerate(PANELS):
        a,b=j*2,j*2+1
        change=odds[b]-odds[a]
        tv=.5*(p[b]-p[a]).abs().sum()
        out.append(dict(panel=kind,long=p[a,3].item(),short=p[b,3].item(),
                        delta=change.item(),tv=tv.item(),duplicate=gap))
    return out


@torch.inference_mode()
def sample(reader,bundle,index,length=128):
    _,_,prompts,tokens,checks=bundle
    queries=[reader.prompt([("user",x)]) for x in prompts]
    assert len(set(map(tuple,queries)))==6 and min(tokens)>=8
    out,live=reader.advance(queries+[queries[0]])
    results=[]
    def save(values,bound,words,at,position):
        for row in measures(values):
            results.append(dict(topic=index,stage=bound,words=words,at=at,tokens=position+1,**row))
    save(out,0,0,"initial",-1)
    for begin in range(0,len(tokens),length):
        block=torch.tensor(tokens[begin:begin+length],device=reader.device)[None,:].expand(7,-1)
        # Read only the selected voltages, using the model's tied output weights.
        y,live=reader.net.sense(block,live)
        for stage,words,site,pos in checks:
            if begin<=pos<begin+block.size(1):
                save(linear(y[:,pos-begin],reader.net.embedding.weight),stage,words,site,pos)
    assert len(results)==(len(checks)+1)*len(PANELS)
    return results


def evaluate(run):
    if not re.fullmatch("[a-z]+(?:base|wide|large)[123]",run):
        raise ValueError("unexpected model")
    torch.set_num_threads(1)
    file,=release.HOME.glob("v2workspace*/"+run+".f32")
    target=file.with_name("breath_"+run+".json")
    if target.exists():
        raise FileExistsError(run)
    start=time.monotonic()
    rows=list(cases())
    assert mark(rows)==FROZEN
    reader=book_reply.load(release.HOME,file)
    scores=[]
    for i,row in enumerate(rows):
        scores.extend(sample(reader,row,i))
        if i%4==3:
            print(run,i+1,round(time.monotonic()-start,2),flush=True)
    result=dict(run=run,weights=digest(file),cases=FROZEN,device=False,
                forced=True,updates=0,seconds=time.monotonic()-start,results=scores)
    tmp=target.with_suffix(".partial")
    with tmp.open("x",encoding="ascii") as stream:
        json.dump(result,stream,allow_nan=False,separators=(",",":"))
    tmp.rename(target)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run")
    evaluate(cli.parse_args().run)
