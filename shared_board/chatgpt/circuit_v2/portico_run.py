"""PORTICO. Earlier route evaluation from private examination signals only."""
from pathlib import Path
import sys
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pitlight_run import Recorded
import duologue_run as earlier
import portico_fit as train
from portico_fit import (place,guard,sha,pin,read,save,setup,base as original,load,PATHS)
from duologue_run import protocol,x

ARMS=PATHS[1:]
MODES=("direct","original","control",*ARMS)


def code():
    return dict(original=pin(earlier.code()),fit=pin(train.code()),here=sha(Path(__file__)))


def reader(h,i,a):
    model,receipt=load(h,i,"local"if a=="control"else a)
    def view(_,args):return (x.mapped(args[0],"middlecov"),*args[1:])
    model.register_forward_pre_hook(view)
    return model,receipt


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
    print("PORTICO paths",i,mode,result["stamp"],result["seconds"],flush=True)


if __name__=="__main__":
    setup()
    for i in sys.argv[3:]:run(Path(sys.argv[1]),Path(sys.argv[1])/"v2inlet27",int(i),sys.argv[2])
