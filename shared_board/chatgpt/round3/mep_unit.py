"""R3MEP. Test grading logic without any fitted network or experimental world."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from mep_report import (PAGES,TEST,materials,parse,judge)
from mep_exam import test,Editor,flatten


@torch.inference_mode()
def confirm():
    torch.set_num_threads(1)
    torch.manual_seed(337)
    m=Editor("C")
    w=materials(116141)
    p={k:test(m,"D",k,d) for k,d in w.items()}
    assert p["exchange"]==p["swapped"]
    by={k:parse(p[k],w[k],k) for k in PAGES}
    assert judge(by)
    for k in ("fixed","away","none","exchange","swapped"):
        world,_,target,_,_=w[k]
        ans=world.goal[torch.arange(TEST)^1] if k in ("exchange","swapped") else world.goal
        p[k].update(actions=flatten(ans),alternate=flatten(target))
        by[k]=parse(p[k],w[k],k)
    assert not judge(by)
    print("Reference passes and rejected controls checked")


if __name__=="__main__":
    confirm()
