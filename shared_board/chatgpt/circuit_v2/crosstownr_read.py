"""Evaluate a single averaged state using the original independent examiner."""
import time,sys,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crosstown_read as r
from crosstown_read import torch,w,guard,note
import crosstownr_receipt as proof
import study_volumes as volume


@torch.no_grad()
def read(home,trial,i,arm,phase):
    d=proof.directory(trial,i,arm)
    assert phase in ("exam","repeat")
    start=time.monotonic()
    temp=guard(trial)
    result=d/(phase+".json")
    meta,curve,data=proof.load(trial,i,arm,not result.exists())
    ref=dict(seed=i,split=arm,n=32000,parent=w.PARENTS[i-1],whole=meta["whole"],
             active=w.AMOUNT,source=meta["source"],receipt=w.digest(d/"ending.json"),raw=meta["unchanged"])
    additional={n:w.digest(Path(__file__).with_name(n+".py"))for n in
                ("crosstownr_receipt","crosstownr_read","crosstownr_worker")}
    if not result.exists():
        net=r.model.create(home/f"v2seafoldcourse{i}",i,"open").requires_grad_(False).eval()
        r.blue.fast.enable(False)
        assert sys.byteorder=="little"
        full=torch.frombuffer(data,dtype=torch.float32)
        offset=0
        for p in net.parameters():
            p.copy_(full[offset:offset+p.numel()].view(p.shape))
            offset+=p.numel()
        assert offset==w.AMOUNT and w.flat(net)==ref["whole"]
        del full,data
        z=r.exam(home,net,ref,d,phase,curve)
        z["scripts"].update(additional)
        if phase=="repeat":assert z==w.read(d/"exam.json")["proof"]
        note(result,dict(proof=z,seconds=time.monotonic()-start,temperatures=[temp,guard(trial)]))
    out=w.read(result)["proof"]
    assert out["ref"]==ref and all(out["scripts"][k]==h for k,h in additional.items())
    if phase=="repeat":assert out==w.read(d/"exam.json")["proof"]
    print("CROSSTOWNR",i,arm,phase,out["result"],[out["panels"][str(j)]["score"]["complete"]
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
