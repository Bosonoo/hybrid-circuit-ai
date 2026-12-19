"""Private MOOR packet integrity and neutral transfer checks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import json
import torch
import numpy as np
from book_stream import Edition,CODE,digest
from book_cell import make,count
from book_train import assign
from book_moor import transplant
from book_moorings import ROOT,Tokenizer,HIDDEN,BLOCK
from book_lantern import key,OMIT,RARE
from vellum_cases import excluded
from fireside_run import check_record
import report


def check(raw):
    codec=Tokenizer.from_file(str(ROOT/"alphabet.json"))
    tokens=raw.numpy()&CODE
    marks=np.flatnonzero(tokens<4)
    _,excluded_questions=excluded()
    held=BLOCK|OMIT|{key(z) for z in excluded_questions}
    assert marks[0]==0 and (len(tokens)-1)==marks[-1]
    total=0
    for i in range(0,len(marks)-1,512):
        pairs=list(zip(marks[i:i+512],marks[i+1:i+513]))
        batch=[(tokens[a+1:b]-8).tolist() for a,b in pairs]
        assert all(min(x,default=0)>=0 for x in batch)
        for (a,b),text in zip(pairs,codec.decode_batch(batch),strict=True):
            assert not HIDDEN.search(text) and not RARE.search(text)
            if tokens[a]==1:
                assert key(text) not in held
                total+=1
    print("checked",total,"owner cues and all reply spans",flush=True)


@torch.inference_mode()
def verify(seed):
    parent="prosebase"+str(seed)
    file,=report.DATA.glob("v2workspace*/"+parent+".f32")
    meta=json.loads(file.with_suffix(".json").read_bytes())
    assert meta["progress"][-1]["sha256"]==digest(file)
    assert meta["progress"][-1]["through"]==32000
    model=make("rail","small",False)
    assign(file,model)
    x=torch.randint(8,4096,(4,244))
    x[:,:2]=torch.tensor([0,1])
    x[:,212:214]=torch.tensor([3,2])
    base,state=model(x)
    for kind in ("skiff","hull","moor"):
        net=make(kind,"small",False)
        transplant(net,model)
        value,trace=net(x)
        assert torch.equal(value,base) and check_record(state,trace[:net.depth])==0.
        print(parent,kind,"exact",base.numel(),"parameters",count(net),
              "state",sum(v.numel() for q in net.initial(1) for v in q),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(4577)
    e=Edition(ROOT,"cpu",1,(3,3,3),weave=True,moor=True)
    print(e.mark,e.shares,flush=True)
    assert e.shares==(5,3,8)
    check(e.series[-1][0])
    del e
    for i in (1,2,3):
        verify(i)
