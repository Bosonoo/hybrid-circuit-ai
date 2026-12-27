"""USHER. Public onset checks and optional private model identity check on CPU."""
from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from usher_say import brake,recent,torch
from usher_run import approve,fit,rows,fingerprint,pin,sha
from usher_report import pressure


def test():
    torch.manual_seed(5538)
    head=brake.GuardCurrent()
    choice=torch.randn(12,17)
    signal=torch.randn(12,15,32)
    raw=torch.randn(12,4096)
    end=torch.zeros(4096)
    end[3]=1.
    relay=SimpleNamespace(book=torch.randn(4096,32),end=end)
    original=recent.project(relay,choice,raw,signal)
    zero,_,_=head(torch.rand(12,20),torch.rand(12,12),"carry")
    assert not zero.any()
    assert torch.equal(original,recent.project(relay,brake.inject(choice,zero),raw,signal))
    assert torch.equal(recent.project(relay,brake.inject(choice,zero+1),raw,signal).argmax(1),torch.full((12,),3))
    dummy=dict(wait=dict(prior="a",state="a",level=[.75],before=[9],emitted=[9]),attempt=[[3]],tape=dict(ids=[[3]]))
    q=pressure(dict(calls=[dummy]*7),3,0)
    assert q["story_stop"]==q["continued_unit"]==q["asked_flip"]==1 and q["story_previous"]==0
    print("USHER connected stop, disabled parity, raw and masked grade checks")


def private(home):
    approve()
    for row in rows("runs","guestpass"):
        stamp={k:row[k]for k in ("floor","gate","exam","replay")}
        i=row["seed"]
        assert pin(stamp)==row["source"]and sha(fit.dest(home,i)/"repeat.json")==row["second"]
        model,end=fit.load(home,i,"carry",stamp)
        assert fingerprint(model.state_dict())==row["carry"]
        assert not any(p.requires_grad for p in model.parameters())
        print("USHER",i,fit.SIZE,"frozen origin verified")


if __name__=="__main__":
    test()
    if len(sys.argv)>1:private(Path(sys.argv[1]))
