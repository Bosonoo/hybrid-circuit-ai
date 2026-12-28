"""TAILGATE. Replay route calibration on the original text histories."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tailgate_fit as f
from tailgate_fit import fit,run,pin,c,read,save,sha,torch,ARMS,guard


def code():return dict(parent=pin(f.code()),replay=sha(Path(__file__)))


def paired(stack,reverse):
    rows={}
    packet=list(f.cases.cases())
    for k in run.order(range(0,len(packet),24),reverse):
        block=packet[k:k+24]
        z=[c.deck()[48+r[1]]for r in block]
        original=[u[5]for u in z]
        roles=[u[6][0]for u in z]
        _,prev=run.contact(stack,original)
        start=run.fingerprint(prev)
        ans={}
        for kind in run.order((2,3),reverse):
            lines=[u[kind]for u in block]
            full,post=run.contact(stack,lines,prev)
            actual=run.decode(stack[2],full[1][0])
            right=run.yes(stack[2],actual,roles)
            assert start==run.fingerprint(prev)
            ans[kind]=[(int(x>0),int(y>0),int(q.all()))for x,y,q in
                 zip(full[-1][5].flatten(),full[-1][6].flatten(),right,strict=True)]
        for n,(name,i,left,right)in enumerate(block):
            act,held,sure=ans[2][n]
            err,kept,_=ans[3][n]
            rows[k+n]=dict(panel=name,j=i,ordinary=pin(left),denied=pin(right),
                      use=act,hold=held,exact=sure,incorrect=err,kept=kept,pair=act*sure*(1-err))
    return [rows[j]for j in range(len(packet))]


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
    challenge=paired(stack,reverse)
    proof=dict(cfg=cfg,earlier=earlier,results=[records[k]for k in keys],challenge=challenge)
    if a=="mean":
        old=read(f.old.place(h,i,"balance")/"exam.json")["proof"]
        assert old["earlier"]==earlier and old["results"]==proof["results"]
    if reverse:assert proof==read(d/"exam.json")["proof"]
    guard(h,start)
    mark=pin(proof)
    save(dest,dict(proof=proof,stamp=mark,seconds=time.monotonic()-start))
    print("TAILGATE",i,a,phase,mark[:12],flush=True)


if __name__=="__main__":
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    for tag in sys.argv[4:]:
        i=int(tag)
        assert c.validate()==c.DECK and f.cases.audit()==f.DECK
        base=fit.source(h,out,i)
        for a in run.order(ARMS,sys.argv[3]=="repeat"):play(h,i,a,base,sys.argv[3])
