"""CUEPOST. Compare command and address preferences from the actual owner edges."""
from pathlib import Path
import sys,copy,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cuepost_fit as train
from cuepost_fit import place,read,save,guard,sha,torch,fit,fingerprint,c,pin,DECK

ALL=("before",*train.ARMS)


def code():
    return dict(parent=pin(train.code()),evaluator=sha(Path(__file__)))


@torch.no_grad()
def observe(net,s,items,reverse):
    rows={}
    for j in list(range(0,len(items),24))[::-1 if reverse else 1]:
        pack=items[j:j+24]
        x,_,valid=s.lines([v[2]for v in pack])
        logits,sites=net(x,valid)
        maximum,idx=logits.softmax(1).max(1)
        addr=sites.argmax(1)
        assert torch.isfinite(logits).all()and torch.isfinite(sites).all()
        for k,(p,n,line,role,pos)in enumerate(pack):
            choose=int(idx[k])
            confident=int(maximum[k]>=.8)
            rows[j+k]=dict(panel=p,j=n,line=pin(line),role=role,position=pos,chosen=choose,confident=confident,
                           high=int(choose==role)*confident,correct=int(choose==role),address=int(addr[k]),
                           confidence_ppm=round(float(maximum[k])*1.e6),score=fingerprint(logits[k].contiguous()),
                           location=fingerprint(sites[k].contiguous()))
    return [rows[k]for k in range(len(items))]


def play(h,i,a,phase,s,original,source,items):
    t=time.monotonic()
    guard(h,t)
    assert phase in ("exam","repeat")
    folder=place(h,i,a)
    folder.mkdir(exist_ok=True,parents=True)
    loc=folder/(phase+".json")
    net=copy.deepcopy(original)
    if a=="before":sha0=source["threader"]
    else:
        f=train.apply(h,i,a,net)
        sha0=f["mark"]["hash"]
        assert source==f["cfg"]["source"]
    assert train.unchanged(net)==train.unchanged(original)
    cfg=dict(seed=i,arm=a,source=sha0,core=pin(source),code=code(),test=pin(items),
             frozen=train.unchanged(net),model=fingerprint(net.state_dict()),deck=DECK,engine=str(torch.__version__))
    if loc.exists():
        doc=read(loc)
        assert doc["proof"]["cfg"]==cfg and pin(doc["proof"])==doc["stamp"]
        return
    obs=observe(net,s,items,phase=="repeat")
    assert fingerprint(net.state_dict())==cfg["model"]
    proof=dict(cfg=cfg,data=obs)
    if phase=="repeat":assert read(folder/"exam.json")["proof"]==proof
    mark=pin(proof)
    guard(h,t)
    save(loc,dict(stamp=mark,proof=proof,seconds=time.monotonic()-t))
    print("CUEPOST",i,a,phase,mark[:12],flush=True)


if __name__=="__main__":
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    assert c.audit()==DECK
    for v in sys.argv[4:]:
        i=int(v)
        guard(h,time.monotonic())
        _,net,s,src=fit.source(h,out,i)
        items=c.evaluate(c.old.Lexicon(h,i))
        assert len(items)==1824
        for a in ALL[::(-1 if sys.argv[3]=="repeat"else 1)]:play(h,i,a,sys.argv[3],s,net,src,items)
