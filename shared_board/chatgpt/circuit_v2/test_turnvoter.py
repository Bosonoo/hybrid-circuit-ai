"""TRAINED and UNUSED are defined using the practice inputs alone."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnvoter_run as r
from turnvoter_run import torch


def run():
    torch.set_num_threads(1)
    src=torch.arange(120,dtype=torch.float32).reshape(24,5)
    seen={9,11,20,21}
    allx={k:r.adjust(src,k,seen) for k in r.ARMS}
    ids=[8,10,12,13,14,15,16,17,18,19,22,23]
    assert torch.equal(allx["neutral"][ids],src[ids]*0.)
    assert torch.equal(allx["rotated"][ids],src[ids].roll(1,0))
    assert torch.equal(allx["skip"],src) and torch.equal(allx["identity"],src)
    assert r.live([11,8,21],"skip",seen)==[11,21]
    for x in r.ARMS[:-1]:
        assert r.live([11,8,21],x,seen)==[11,8,21]
    tape=r.p.tape()
    known=r.learned(tape)
    assert len(known)==419
    assert len(set(y for v in r.cases.hold() for y in tape[v])-known)==150
    assert min(len(r.live(tape[s],"skip",known)) for s in r.cases.hold())==3
    assert r.duplicates(tape,known,"electrical","identity")==0
    print("Fixed course, timing controls and inactive rows checked")


if __name__=="__main__":
    run()
