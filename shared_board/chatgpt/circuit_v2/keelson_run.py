"""KEELSON. Separate the effect of the request on the bank, the focus and the later subject."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cargo_run as base
from cargo_run import pa,src,torch,read,save,sha,fingerprint,rows,order,decode,yes,direct,pin
from cargo_cases import plan,deck,SCENES
from cargo_cell import step,key
from torch.nn import functional as F
ROOT="v2keelson28"


def folder(h,i):
    d=h/ROOT/str(i)
    assert i in (1,2,3)and h.is_dir()and d.resolve()==d and not any((q/".git").exists()for q in d.parents)
    return d


def versions():
    return dict(source=pin(base.code()),run=sha(Path(__file__)))


def source(h,i):
    d=base.locate(h,i)
    doc=read(d/"exam.json")
    rec,=[v for v in rows("runs","cargo")if v["seed"]==i]
    assert doc["proof"]==read(d/"repeat.json")["proof"]
    assert rec["exam"]==doc["stamp"]==pin(doc["proof"])and rec["repeat"]==sha(d/"repeat.json")
    assert doc["proof"]["cfg"]["files"]==base.code()
    return doc["proof"]


def sharpen(stack,bank,focus,line,record):
    f,layer,s,reader=stack
    addr=key(line)
    q=record[2][2]
    # Reconstruct the unblended read exactly before changing its direction.
    backup=src.cell.inherited.contact(f,layer,bank,line,focus,"both")[1][0]
    read=record[-1][5]
    score=(addr@q[:,:,None]).squeeze(-1).masked_fill(~line[2],-1.e4)
    soft=(score*24.).softmax(1)
    winner=score.argmax(1)
    hard=F.one_hot(winner,score.shape[1]).float()
    out=[]
    for w in (soft,hard):
        value=(w[:,None]@line[1]).squeeze(1)
        signal=src.cell.apply(f,bank,value)
        test=record[1][0].clone()
        test[:,5:]+=(1.-read[:,:,None])*(signal[:,5:]-backup[:,5:])
        out.append(test)
    return out,(hard[:,None]@line[1]).squeeze(1),read[:,0]


def lab(stack,p,j,ref,reverse):
    f,layer,s,reader=stack
    group=deck()[j:j+12]
    lines,roles=zip(*(plan(t,p)for t in group),strict=True)
    start,other=zip(*roles,strict=True)
    features=[s.lines(list(chord))for chord in zip(*lines,strict=True)]
    question=s.lines([t[7]for t in group])
    b=f.initial(12)
    live=(b,src.cell.inherited.empty(b),b.new_zeros(12,64,64))
    def call(state,x):
        record,reg,detail=step(f,layer,reader,state[0],x,state[1],state[2],"register")
        return record,(record[0],record[3],reg)
    for text in features[:-1]:
        _,live=call(live,text)
    assert fingerprint(live)==ref["state"]and fingerprint(live[:2])==ref["anchor"]
    first,post=call(live,features[-1])
    before=fingerprint(post)
    assert fingerprint(post[:2])==ref["after"]
    later,done=call(post,question)
    assert fingerprint(done[:2])==ref["final"]
    def got(sig):return yes(s,decode(s,sig),other)[:,2]
    fields=dict(initial=yes(s,decode(s,first[1][0]),start).all(1),later=got(later[1][0]))
    assert [pin(r)for r in decode(s,first[1][0]).tolist()]==[u["answer"]for u in ref["examples"]]
    for mode in order(("bank","focus","both"),reverse):
        previous=live[:2]if mode=="both"else (live[0],post[1])if mode=="bank"else(post[0],live[1])
        test,_=call((*previous,post[2]),question)
        fields[mode]=got(test[1][0])
    (soft,hard),nearest,strength=sharpen(stack,post[0],post[1],question,later)
    fields.update(soft=got(soft),hard=got(hard),switch=strength.gt(0))
    # True keys below are examiner-only. Never enter any of the interventions.
    keys=torch.stack([s.word(t[0])[32:96]for t in other])
    fields["named"]=nearest[:,:64].eq(keys).all(1)
    for a,state in (("old",live),("new",post)):
        seen=direct(f,s,state[0],other)
        fields[a]=seen[:,2]
        fields[a+"_pair"]=seen[:,1:].all(1)&direct(f,s,state[0],start)[:,1:].all(1)
    assert fingerprint(live)==ref["state"]and fingerprint(post)==before
    out=[]
    for n,v in enumerate(ref["examples"]):
        record={k:int(x[n])for k,x in fields.items()}
        assert record["initial"]==v["internal"]and record["later"]==v["later"]and record["old_pair"]==v["address"]
        out.append(dict(panel=p,j=n+j,**record))
    return out


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")
    d=folder(h,i)
    d.mkdir(parents=True,exist_ok=True)
    begin=time.monotonic()
    def guard():
        assert time.monotonic()-begin<2400 and shutil.disk_usage(h).free>=17*2**30
        assert sum(f.stat().st_size for f in d.parent.rglob("*")if f.is_file())<2**28
    guard()
    rev=phase=="repeat"
    src0=source(h,i)
    cfg=dict(seed=i,reference=pin(src0),code=versions(),model=src0["cfg"]["model"],engine=str(torch.__version__))
    dst=d/(phase+".json")
    if dst.exists():
        found=read(dst)
        assert found["stamp"]==pin(found["proof"])and found["proof"]["cfg"]==cfg
        if rev:assert found["proof"]==read(d/"exam.json")["proof"]
        return
    core,meta=pa.old.source(h,out,i)
    model,_=pa.update.load(h,i,"full_range",core[-1])
    assert pin(meta)==src0["cfg"]["source"]and fingerprint(model.state_dict())==cfg["model"]
    tasks=[(p,j)for p in SCENES for j in range(48,96,12)]
    reference=dict(zip(tasks,src0["data"],strict=True))
    results={}
    for p,j in order(tasks,rev):
        results[p,j]=lab((*core[:-1],model),p,j,reference[p,j]["cases"]["register"],rev)
        if len(results)%35==0:
            guard()
            print("KEELSON",i,phase,len(results),round(time.monotonic()-begin,1),flush=True)
    proof=dict(cfg=cfg,data=[r for k in tasks for r in results[k]])
    if rev:assert proof==read(d/"exam.json")["proof"]
    guard()
    save(dst,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-begin))


if __name__=="__main__":
    pa.fit.setup()
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
