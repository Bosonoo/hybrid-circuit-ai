"""Use the original examiner on a single shared language writer."""
from pathlib import Path
import sys,time,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crosstown_read as r
from crosstown_read import torch,w,guard,note
import breakwater_pack as h
import study_volumes as volume


def location(trial,i,a):
    assert i in (1,2,3) and a in h.ALLOW
    root=trial/f"v2breakwater{i}"
    paths=[f for f in (root/a,*root.glob(f"leased_{a}_*")) if (f/"return.json").is_file()]
    assert len(paths)==1
    return paths[0]


@torch.no_grad()
def read(home,trial,i,arm,phase):
    d=location(trial,i,arm)
    assert phase in ("exam","repeat")
    start=time.monotonic()
    temp=guard(trial)
    result=d/(phase+".json")
    data=bytearray()
    meta=h.verify(d,i,arm,data if not result.exists()else None)
    ref=dict(seed=i,split=arm,n=h.END,parent=w.PARENTS[i-1],whole=meta["whole"],
             active=w.AMOUNT,fit=w.digest(d/"fit.json"),receipt=w.digest(d/"return.json"))
    extra={n:w.digest(Path(__file__).with_name(n+".py")) for n in
           ("breakwater_core","breakwater_rule","breakwater_pack","breakwater_read","breakwater_run","breakwater_fit")}
    if not result.exists():
        net=r.model.create(home/f"v2seafoldcourse{i}",i,"open").requires_grad_(False).eval()
        r.blue.fast.enable(False)
        assert sys.byteorder=="little"
        flat=torch.frombuffer(data,dtype=torch.float32)
        offset=0
        for p in net.parameters():
            p.copy_(flat[offset:offset+p.numel()].view(p.shape))
            offset+=p.numel()
        assert offset==w.AMOUNT and w.flat(net)==ref["whole"]
        del flat,data
        z=r.exam(home,net,ref,d,phase,w.read(d/"fit.json")["curve"])
        z["scripts"].update(extra)
        if phase=="repeat":
            assert z==w.read(d/"exam.json")["proof"]
        note(result,dict(proof=z,seconds=time.monotonic()-start,temperatures=[temp,guard(trial)]))
    out=w.read(result)["proof"]
    assert out["ref"]==ref and all(out["scripts"][k]==v for k,v in extra.items())
    if phase=="repeat":
        assert out==w.read(d/"exam.json")["proof"]
    print("BREAKWATER",i,arm,phase,out["result"],[out["panels"][str(j)]["score"]["complete"]
          for j in range(4)],out["ordinary"]["complete"],out["fire"]["summary"]["cause"],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    trial=Path(sys.argv[2])
    home=volume.split(Path(sys.argv[1]),trial)
    for arg in sys.argv[4:]:
        i,a=arg.split("/")
        read(home,trial,int(i),a,sys.argv[3])
        gc.collect()
        torch.cuda.empty_cache()
