"""Check SLATE at the same light inputs and weights as its held controls."""
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

from book_cell import count,make
from book_stream import Edition,digest,train_cost,CODE,ANSWER
from book_train import assign
from book_slate import transplant
from fireside_run import check_record
import report


DATA="f84a53f46ed1771b41a30e56d63a9c4b07a9609ae8d36487e18ad8ae0cfc1423"


@torch.inference_mode()
def audit(seed):
    d=report.DATA/"v2books"/"edition1"
    e=Edition(d,"cpu",seed,(3,2,3),pad=True,bookmark=True,scrap=True,dispatch=True)
    assert e.mark==DATA and e.shares==(5,3,8)
    pair,early=e.brief_batch(0,256)
    x=pair[:,:-1]
    assert ((x&CODE)==7).any()
    label="prosebase"+str(seed)
    src,=report.DATA.glob("v2workspace*/"+label+".f32")
    doc=json.loads(src.with_suffix(".json").read_bytes())
    assert doc["progress"][-1]["through"]==32000
    assert digest(src)==doc["progress"][-1]["sha256"]
    base=make("rail",fast=False)
    assign(src,base)
    pred,tail=base((x&CODE).long())
    print(label,e.mark,pred.numel(),flush=True)
    for kind in ("silt","reed","slate"):
        net=make(kind,fast=False)
        transplant(net,base)
        out,st=net.practice(x,None)
        assert check_record(tail,st[:base.depth])==0 and torch.equal(out,pred)
        # Alter the answer label on every contact, retain light and words.
        y,clone=net.practice(x^ANSWER,None)
        assert check_record(clone,st)==0 and torch.equal(out,y)
        loss=train_cost(out,pair[:,1:],early,True,True)
        assert torch.isfinite(loss) and loss>0.
        print(kind,count(net),sum(v.numel() for q in net.initial(1) for v in q),
              float(loss),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(77)
    for seed in (1,2,3):
        audit(seed)
