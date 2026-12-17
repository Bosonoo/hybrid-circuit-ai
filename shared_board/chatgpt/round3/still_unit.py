"""R3STILL. Check the examiner against Y8 on an untrained hand."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from still_cell import Watch
from still_exam import movie,ve
from still_report import groups


@torch.no_grad()
def verify():
    torch.manual_seed(3561)
    net=Watch("C")
    n,t,seed=12,175,12117
    st=net.initial(n)
    def test(frames,on,off,worlds):
        nonlocal st
        hand=torch.from_numpy(np.array([w.pos for w in worlds],np.float32))
        st,move,v,_,_=net(torch.from_numpy(frames),hand,st)
        return move.numpy(),v.numpy().astype(np.float64),None
    base=ve.run_bench(test,"PF",B=n,T=t,seed=seed)
    out=groups(movie(net,"both","grey",n,t,seed))
    names=dict(V2_hit_within_2s_pct="new",V2_targets="new_n",V2_median_ms="new_ms",
               V2_directness="new_direct",stop_err_median_px="new_error",stop_err_mean_px="new_error_avg",
               V2s_hit_within_2s_pct="cold",V2s_targets="cold_n",V3_quiet_pct="quiet",V3_stretches="stretches")
    for key,value in base.items():
        alt=out[names[key]]
        assert alt==value or abs(value-alt)<=.00501,(key,alt,value)
    assert len(names)==len(base)
    print("Untrained Y8 examination matches the original ten fields")
    for family in "CG":
        net=Watch(family)
        assert sum(p.numel() for p in net.parameters())==1313
        still=torch.zeros(2,128,128)
        still[:,16:20,16:20]=.85
        pos=torch.full((2,2),91.)
        v=net.initial(2)
        v,items=net.see(still,pos,v,"event")
        assert not v.motion.any() and not items.exists[:,2:].any()
        v,items=net.see(still,pos,v,"both")
        assert not v.motion.any() and items.exists[:,2:].any()
        nxt=net.see(still,pos,v,"both",False)[1]
        assert not nxt.exists.any()
        assert v.surface.sum()>0
        v,items=net.see(torch.zeros_like(still),pos,v,"event")
        assert v.motion.min()<0
        print(family,"state, time, availability checked")


if __name__=="__main__":
    torch.set_num_threads(1)
    verify()
