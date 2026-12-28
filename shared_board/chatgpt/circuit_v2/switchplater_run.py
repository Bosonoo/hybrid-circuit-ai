"""SWITCHPLATER. Replay the two calibrations on the original text histories."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import switchplater_fit as f
from switchplater_fit import fit,run,pin,c,read,save,sha,torch,ARMS,guard


def code():return dict(parent=pin(f.code()),replay=sha(Path(__file__)))


@torch.no_grad()
def play(h,i,a,base,phase):
    start=time.monotonic()
    guard(h,start)
    assert phase in ("exam","repeat")
    reverse=phase=="repeat"
    model,rec=f.load(h,i,a)
    assert rec["cfg"]["source"]==base[-1]
    stack=(*base[:3],model)
    cfg=dict(arm=a,i=i,source=rec["mark"]["hash"],code=code(),deck=c.DECK,
             prior=pin(run.old.deck()),engine=str(torch.__version__))
    d=f.place(h,i,a)
    dest=d/(phase+".json")
    if dest.exists():
        x=read(dest)
        assert x["proof"]["cfg"]==cfg and x["stamp"]==pin(x["proof"])
        return
    earlier=run.regression(stack,reverse)
    records={}
    keys=[(p,j)for p in c.TRIALS for j in range(0,96,24)]
    for p,j in run.order(keys,reverse):
        records[p,j]=run.trace(stack,c.deck()[j:j+24],p,"both")
        if j==0:guard(h,start)
    proof=dict(cfg=cfg,earlier=earlier,results=[records[k]for k in keys])
    if reverse:assert proof==read(d/"exam.json")["proof"]
    guard(h,start)
    mark=pin(proof)
    save(dest,dict(proof=proof,stamp=mark,seconds=time.monotonic()-start))
    print("SWITCHPLATER",i,a,phase,mark[:12],flush=True)


if __name__=="__main__":
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    for tag in sys.argv[4:]:
        i=int(tag)
        assert c.validate()==c.DECK
        base=fit.source(h,out,i)
        for a in run.order(ARMS,sys.argv[3]=="repeat"):play(h,i,a,base,sys.argv[3])
