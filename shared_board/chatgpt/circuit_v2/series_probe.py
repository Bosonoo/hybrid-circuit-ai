"""Direct glyph-order controls. None of these direct scores qualify a policy."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
from assent import support
import checkpoint as ck
from fit_series import stimulation
import order_world as world
from paper_window import Pad
from series_order import accumulate,K,RANK,LIMIT,Ordered,residual,rotate
from trainer import now
from visit_full import fp


@torch.no_grad()
def compare(a):
    net,d=assembly.load(a.checkpoint,"cpu")
    import word_clock
    assert isinstance(net,Ordered)
    excite=word_clock.stimulation if type(net) is word_clock.Cadence else stimulation
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    seed=net.core.seed
    info=dict(seed=seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),device="cpu",
              os_input=False,usd=0,threshold=LIMIT,training=world.TRAIN+seed)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=ck.source()))
    train=world.practise(seed)
    pad=Pad("cpu")
    torch.manual_seed(5800217+seed)
    gate=torch.nn.GRUCell(K,K).requires_grad_(False)
    # Fixed random recurrent features, no policy access. Same number of
    # learned readout coefficients. The GRU has extra frozen coefficients.
    gru=lambda x,l:gate(l,x)
    panels=[]
    for arm,step in (("ordered",rotate),("sum",accumulate),("gru",gru)):
        fixed=sum(v.numel() for v in gate.parameters()) if arm=="gru" else 0
        b,_=support(excite(net,pad,train,step))
        assert len(b)==RANK
        if arm=="ordered":
            assert torch.allclose(b,net.chronology_basis)
        for split in world.ORIGINS:
            pairs,labels=world.pairs(split)
            yes=[x[3] for x in pairs]
            no=[x[4] for x in pairs]
            distance=residual(excite(net,pad,yes+no,step),b)
            y,n=distance[:,0].chunk(2)
            for label in ("all",*world.CASES):
                mask=torch.tensor([label=="all" or g==label for g in labels])
                pos,neg=y[mask],n[mask]
                row=dict(arm=arm,split=split,origin=world.ORIGINS[split],group=label,
                      n=len(pos),approve=int((pos<=LIMIT).sum()),false=int((neg<=LIMIT).sum()),
                      both=int(((pos<=LIMIT)&(neg>LIMIT)).sum()),max_approved=float(pos.max()),
                      min_negative=float(neg.min()),fixed=fixed,fit=b.numel())
                panels.append(row)
                if label=="all":
                    print(arm,split,row["approve"],row["false"],row["both"],flush=True)
    ck.record(folder/"series_probe.json",dict(**info,panels=panels))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    compare(p.parse_args())
