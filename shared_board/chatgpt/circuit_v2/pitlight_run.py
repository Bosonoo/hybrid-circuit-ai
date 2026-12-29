"""PITLIGHT. Earlier route evaluation from private examination signals only."""
from collections import Counter
from pathlib import Path
import time,sys
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import duologue_run as earlier
import pitlight_fit as train
from pitlight_fit import (place,guard,sha,pin,read,save,torch,setup,original,load,ALL)
from duologue_run import protocol,x

ARMS=ALL[1:]
MODES=("direct","original","control",*ARMS)


def code():
    return dict(original=pin(earlier.code()),fit=pin(train.code()),here=sha(Path(__file__)))


def reader(h,i,a):
    model,receipt=load(h,i,"equal"if a=="control"else a)
    def view(_,args):return (x.mapped(args[0],"middlecov"),*args[1:])
    model.register_forward_pre_hook(view)
    return model,receipt


class Recorded:
    def __init__(self,h,i):
        d=original.place(h,i)
        self.root=d/"exam_only"
        assert self.root==self.root.resolve()
        a,b=[read(d/(k+".json"))for k in ("exam","repeat")]
        assert a["proof"]==b["proof"]and a["stamp"]==b["stamp"]==pin(a["proof"])
        proof=read(self.root/"proof.json")
        assert proof["cfg"]==a["proof"]["cfg"]and proof["cfg"]["code"]==earlier.code()
        assert proof["cfg"]["seed"]==i
        self.calls=Counter()
        self.files={}
        for key,mark,n,m in proof["calls"]:
            self.calls[key]+=1
            assert self.files.setdefault(key,(mark,n,m))==(mark,n,m)
        self.receipt=pin(proof)
        self.basis=x.origin(h,i)["basis"]
        self.started=False

    def __call__(self,author,p,lines):
        if not self.started:
            assert train.fingerprint(p)==self.basis
            self.started=True
        key=pin(lines)
        self.calls[key]-=1
        assert self.calls[key]>=0
        loc=self.root/(key+".pt")
        mark,n,m=self.files[key]
        assert loc.resolve()==loc and 0<loc.stat().st_size<12*2**20 and sha(loc)==mark
        z=torch.load(loc,map_location="cpu",weights_only=True)
        assert z["key"]==key
        (features,mask),size,work=z["values"]
        assert (size,work)==(n,m) and mask.shape==features.shape[:2]
        assert features.size(2)==136 and features.size(0)==len(lines)
        return (features,mask),n,m


def run(h,out,i,mode):
    d=place(h,i)
    assert mode in ("exam","repeat")
    data=read(original.place(h,i)/"material.json")
    assert data==read(x.place(h,i)/"material.json")and data["cfg"]==x.origin(h,i)
    if not (d/"material.json").exists():save(d/"material.json",data)
    assert read(d/"material.json")==data
    earlier_shots=Recorded(h,i)
    dest=d/(mode+".json")
    previous=dest.exists()
    with patch.object(x,"extract",earlier_shots),patch.object(train,"load",reader),patch.multiple(
             protocol,train=train,place=place,code=code,ARMS=ARMS,MODES=MODES,guard=guard):
        protocol.run(h,out,i,mode)
    if not previous:assert earlier_shots.started and not any(earlier_shots.calls.values())
    result=read(dest)
    assert result["stamp"]==pin(result["proof"])and result["proof"]["cfg"]["code"]==code()
    note=d/("exposures_"+mode+".json")
    if not previous and not note.exists():
        save(note,dict(source=earlier_shots.receipt,receipt=result["stamp"],n=len(earlier_shots.files)))
    assert read(note)==dict(source=earlier_shots.receipt,receipt=result["stamp"],n=len(earlier_shots.files))
    print("PITLIGHT paths",i,mode,result["stamp"],result["seconds"],flush=True)


if __name__=="__main__":
    setup()
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
