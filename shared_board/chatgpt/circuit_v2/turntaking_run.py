"""TURNTAKING. Replay the same ordinary request deck on matched synthetic authors."""
from pathlib import Path
import sys
import gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import blueleaf_read as e
from blueleaf_read import w,torch,b,guard


@torch.no_grad()
def run(home,seed,arm,phase):
    assert arm in b.ARMS and phase in ("exam","repeat")
    guard(home)
    n=1000
    loc,net,ref=e.old.checkpoints(home,seed,arm,n)
    baseline=w.read(loc/f"eval{n}_repeat.json")["proof"]
    assert baseline==w.read(loc/f"eval{n}_exam.json")["proof"]
    assert baseline["whole"]==w.flat(net) and baseline["ref"]==ref
    ref.update(split=arm)
    e.daily(home,seed,n,phase,loc,net,ref)
    a=w.read(loc/f"ordinary{n}_{phase}.json")["proof"]
    assert a["input"]==w.read(e.p.here(home,seed,"parent")/"ordinary0_repeat.json")["proof"]["input"]
    assert a["whole"]==baseline["whole"]


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)>3
    for spec in sys.argv[3:]:
        s,a=spec.split("/")
        run(Path(sys.argv[1]),int(s),a,sys.argv[2])
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
