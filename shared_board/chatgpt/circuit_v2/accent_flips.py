"""ACCENT. Which matched reversals fail? Use only the numeric trial flags."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import accent_grade as a

FACTORS=("order","assignment","effect","layout")


def measure(key,items):
    # The original generator stores 2 orders, 2 assignments, 2 goals and a wait, 2 layouts.
    bits=np.frombuffer(items,dtype="<u2").reshape(243,2,2,3,2)
    assert np.all(bits[:,:,:,:2,:]&2) and not (bits[:,:,:,2]&2).any()
    active=bits[:,:,:,:2].astype(int)
    assert active.size==3888
    def mask(label):return (active>>a.FEATURES.index(label))&1>0
    on=mask("toward")
    ok=mask("ok")
    still=~mask("motion")
    early=mask("early")
    assert not (still & (on|ok)).any()
    label=dict(zip(a.DIMS,key))
    for axis,name in enumerate(FACTORS,1):
        def parts(test):
            return np.moveaxis(test,axis,-1).astype(np.int16).reshape(-1,2).sum(-1)
        def opposite(test):return int((parts(test)==2).sum())
        def varies(test):return int((parts(test)==1).sum())
        first=opposite(on)
        exact=opposite(ok)
        both=opposite(on&ok)
        row=dict(**label,flip=name,n=1944,first=first,one_toward=varies(on),
                 correct=exact,one_correct=varies(ok),drop=first-both,recovered=exact-both,
                 no_motion=int((parts(still)>0).sum()),premature=int((parts(early)>0).sum()),
                 two_moves=opposite(~still&~early),
                 first_group=int(on.reshape(243,-1).all(1).sum()),
                 exact_group=int(ok.reshape(243,-1).all(1).sum()))
        assert first*2+row["one_toward"]==on.sum() and exact*2+row["one_correct"]==ok.sum()
        assert 0<=both<=min(first,exact)
        yield row


def generate():
    trials=defaultdict(bytearray)
    for r in a.table("trials"):
        key=tuple(r[k]for k in a.DIMS)
        assert len(trials[key])==2*int(r["at"])
        trials[key].extend(bytes.fromhex(r["bits"][1:]))
    original={tuple(v[k]for k in a.DIMS):v for v in a.table("summary")}
    assert set(trials)==set(original)
    for key,v in trials.items():
        assert a.digest(v)==original[key]["fingerprint"]
        for row in measure(key,v):
            assert row["exact_group"]==int(original[key]["full"])
            if row["flip"]=="layout":assert row["correct"]==int(original[key]["both"])
            yield row


def check():
    # Correct directions only on the left layout. Lifting the layout bit alone breaks every pair.
    pattern=np.zeros((243,2,2,3,2),dtype="<u2")
    pattern[:,:,:,:2,:]=2+16
    pattern[:,:,:,:2,0]+=513
    rows=list(measure(["0"]*5,pattern.tobytes()))
    assert [r["first"]for r in rows]==[972,972,972,0]
    for i in range(1,4):
        copy=pattern.copy()
        working=np.swapaxes(copy[:,:,:,:2,:],i,4)
        altered=working.copy()
        copy[:,:,:,:2,:]=altered
        values=[r["correct"] for r in measure(["0"]*5,copy.tobytes())]
        assert values[i-1]==0 and sum(values)==2916
    print("ACCENT flip order verified")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check()
    if sys.argv[1:]!=["check"]:
        assert sys.argv[1:]in (["write"],["test"])
        rows=list(generate())
        if sys.argv[1]=="write":a.output("flips",rows)
        assert [{k:str(v)for k,v in r.items()} for r in rows]==a.table("flips")
        print("ACCENT",len(rows),"paired reversals verified")
