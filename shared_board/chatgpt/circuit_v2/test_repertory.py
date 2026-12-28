"""Course controls and reference identity before any extended training."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import repertory_train as fit
import repertory_curve as run
from matinee_cases import deck,seal
from matinee_run import TEST
from playroom_cases import SPECIAL,work


def check():
    assert len(SPECIAL)==240 and seal()==TEST
    assert len(run.PUBLIC)==4 and all(len(run.scene.play(k))==24 for k in run.PUBLIC)
    assert run.parent.QUEST==run.scene.seal()
    for i in (1,2,3):
        for j in SPECIAL:
            twin=work(i,j)[1]
            assert twin[0][1][1]!=twin[1][1][1]and twin[0][0]==twin[1][0]
        assert len({(q["origin"],q["r"])for q in deck(i)})==48
        assert fit.last.proof(i,"aligned")==fit.full.proof(i,"twelve")
    for a in fit.ARMS:
        for b in range(1,5):assert fit.parse(f"2/{a}/{b}")== (2,a,b)
    assert fit.last.TRAIN==fit.ACTIVE["last"]and fit.full.TOTAL["twelve"]==fit.ACTIVE["full"]
    assert 9*(12*sum(fit.ACTIVE.values())+32*2**20)<6*2**30
    print("REPERTORY matched lessons and prompts, held checks, footprint verified")


if __name__=="__main__":
    check()
    if len(sys.argv)>1:
        for a in fit.ARMS:
            h=Path(sys.argv[1]);d=fit.place(h,1,a,1)
            cfg=fit.snapshot(h,1,a,1)
            obj=fit.torch.load(d/"step640.pt",map_location="cpu",weights_only=True)
            assert obj["cfg"]==cfg["cfg"]and len(obj["opt"]["param_groups"])==(3 if a=="last"else 4)
            assert set(int(v["step"])for v in obj["opt"]["state"].values())=={640}
            print(a,"source",cfg["mark"]["model"][:16],"steps",len(obj["tape"]),"optimizer blocks",
                len(obj["opt"]["state"]))
            del obj
