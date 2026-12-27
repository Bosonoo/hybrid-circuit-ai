"""BOOKCLOTH. Re-index only parity receipts before exact reverse-run comparison.

Record their original sequence too. Never reorder messages, outputs, states or trials.
"""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bookcloth_read import torch,read,save,pin,fit,sha,path,act,exam,scripts,w,tr,LIMIT,old


def plan(reverse):
    out=["opening"+str(j)for j in range(4)]
    for k in old.order(w.BRANCH,reverse):
        out.append(k)
        if k=="story":out.append("refusal")
    assert len(set(out))==len(out)==10
    return out


def restore(books):
    receipts=[]
    source=plan(True)
    target=plan(False)
    for k in sorted(books):
        parity=books[k]["base"]["parity"]
        index=dict(zip(source,parity,strict=True))
        receipts.append(list(parity))
        parity[:]=[index[t]for t in target]
    return receipts


@torch.no_grad()
def repeat(home,out,i,a):
    folder=path(home,i,a)
    dst=folder/"repeat.json"
    source=read(folder/"exam.json")
    expected=source["proof"]
    assert source["stamp"]==pin(expected)and expected["scripts"]==scripts()
    fix=sha(Path(__file__))
    if dst.exists():
        info=read(dst)
        assert info["proof"]==expected and info["parity_reader"]==fix
        return
    start=time.monotonic()
    temps=[]
    def watch():
        temps.append(fit.old.status(home,start))
        assert torch.cuda.max_memory_allocated()<6.5*2**30
        assert sum(u.stat().st_size for u in folder.iterdir()if u.is_file())<=160*2**20
    watch()
    agent,model=act(home,out,i,a)
    ticks=agent.clock.ticks
    data=exam(agent,a,True,watch)
    assert fit.fingerprint(agent.net.state_dict())==model["model"]
    v=dict(seed=i,arm=a,model=model,records=data,limit=LIMIT,deck=tr.PIN,scripts=scripts(),
           start=ticks,steps=agent.clock.ticks-ticks,engine=str(torch.__version__))
    before=pin(v)
    raw=restore(data)
    assert v==expected and pin(v)==source["stamp"]
    watch()
    save(dst,dict(proof=v,stamp=pin(v),seconds=time.monotonic()-start,original=raw,raw=before,
        parity_reader=fix,peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("BOOKCLOTH parity",i,a,v["steps"],pin(v)[:12],round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and sys.argv[3]=="repeat"
    for bit in sys.argv[4:]:
        i,m=bit.split("/")
        repeat(Path(sys.argv[1]),Path(sys.argv[2]),int(i),m)
