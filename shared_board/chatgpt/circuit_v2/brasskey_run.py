"""BRASSKEY. CPU only. Record electrical contacts without invoking the author's text decoder."""
from pathlib import Path
import sys,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ballotboxr_run as old
from ballotboxr_run import train,fit,c,DECK,save,read,torch,pin,sha,fingerprint
import sparekeyr_run as earlier
import brasskey_cell as current
from brasskey_cell import Port,amount,MODES,step
from paperclip_cases import PANELS,tasks,syllabus
from loom_counts import rows
import bookcloth_cell
from switchplate_say import freeze

ROOT="v2brasskey28"
REFERENCE="0854cdd2215af79654e165898ad75fe5206cabd24f12c3ed3d11a5a6e1958d2d"


def code():
    return dict(left=pin(old.code()),right=pin(earlier.code()),**{
        k:sha(Path(__file__).with_name(k+".py"))for k in ("brasskey_cell","brasskey_run","paperclip_cases")})


def place(h,i):
    d=h/ROOT/str(i)
    assert i in (1,2,3)and d==d.resolve()and h.is_dir()and not any((u/".git").exists()for u in d.parents)
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2*2**30


def load(h,out,i):
    floor,layer,s,src=fit.source(h,out,i)
    v,z=train.load(h,i,"guide")
    receiver=train.Receiver(layer,v)
    r,=[t for t in rows("runs","ballotboxr")if t["arm"]=="guide"and t["seed"]==i]
    assert src==z["cfg"]["source"]and fingerprint(receiver.state_dict())==r["model"]
    g,y=earlier.learn.load(h,i,"last_apart")
    t,=[e for e in rows("runs","sparekeyr")if e["arm"]=="last_apart"and e["seed"]==i]
    assert t["model"]==fingerprint(g.state_dict())and y["mark"]["file"]==t["file"]
    assert sha(earlier.place(h,i,"last_apart")/"repeat.json")==t["repeat"]
    items=c.evaluate(c.old.Lexicon(h,i))
    assert pin(items)==r["test"]and len(items)==2976
    witnesses={}
    for arm,name in (("before","native"),("guide","full")):
        p=old.place(h,i,arm)
        a,b=(read(p/f"{phase}.json")for phase in ("exam","repeat"))
        row,=[o for o in rows("runs","ballotboxr")if o["seed"]==i and o["arm"]==arm]
        assert sha(p/"repeat.json")==row["repeat"]and a["proof"]==b["proof"]and a["stamp"]==b["stamp"]==pin(a["proof"])
        assert a["proof"]["cfg"]["code"]==old.code()and row["exam"]==a["stamp"]
        witnesses[name]=a["proof"]["data"]
    info=dict(seed=i,earlier=pin(src),gate=t["model"],receiver=r["model"],test=r["test"],
              cases=REFERENCE,code=code(),engine=str(torch.__version__))
    return (floor,receiver,s,g),items,witnesses,info


def observe(parts,items,witnesses,reverse):
    _,layer,s,gate=parts
    replies={a:{}for a in MODES}
    for j in list(range(0,len(items),24))[::-1 if reverse else 1]:
        lines=items[j:j+24]
        seen=s.lines([y[2]for y in lines])
        x,_,valid=seen
        flags=gate.levels(gate(seen,"both")[0])[1]
        for a in MODES:
            alpha=amount(flags,a)
            logits,sites=Port(layer,alpha)(x,valid)
            maximum,idx=logits.softmax(1).max(1)
            addr=sites.argmax(1)
            assert torch.isfinite(logits).all()and torch.isfinite(sites).all()
            for k,(p,n,line,role,pos)in enumerate(lines):
                choose=int(idx[k])
                confident=int(maximum[k]>=.8)
                u=dict(panel=p,j=n,line=pin(line),role=role,position=pos,chosen=choose,confident=confident,
                       high=int(choose==role)*confident,correct=int(choose==role),address=int(addr[k]),
                       confidence_ppm=round(float(maximum[k])*1.e6),score=fingerprint(logits[k].contiguous()),
                       location=fingerprint(sites[k].contiguous()))
                if a in witnesses:assert witnesses[a][j+k]==u,(a,p,n)
                replies[a][j+k]=dict(**u,gain=round(1.e6*float(alpha[k,0])))
    return {a:[r[k]for k in range(len(items))]for a,r in replies.items()}


def chain(parts,lines,a):
    floor,layer,s,g=parts
    bank=floor.initial(1)
    prior=bookcloth_cell.empty(bank)
    out=[]
    for prompt in lines:
        features=s.lines([prompt])
        m,(sig,mode),_,post,prime,marks,_,info=step(floor,layer,g,bank,features,prior,a)
        assert all(u.isfinite().all()for u in (m,sig,mode,post,prime))and m.abs().max()<=1.
        top=(sig@s.book.t()).topk(2,dim=-1)
        v,=torch.where(top.values[:,:,0]>top.values[:,:,1],top.indices[:,:,0],-1).tolist()
        out.append(dict(bank=freeze(m),signals=freeze(sig),command=int(marks[0].argmax()),
             site=int(marks[1].argmax()),read=info[5].item(),hold=info[6].item(),
             mass=marks[0][0].tolist(),lexical=v,prime=freeze(prime)))
        bank,prior=m,post
    return out


def execute(h,out,i,phase):
    assert phase in ("exam","repeat")and syllabus(i)==REFERENCE and c.audit()==DECK
    d=place(h,i)
    d.mkdir(exist_ok=True,parents=True)
    t=time.monotonic()
    guard(h,t)
    parts,items,witnesses,info=load(h,out,i)
    loc=d/(phase+".json")
    rev=phase=="repeat"
    if loc.exists():
        x=read(loc)
        assert x["stamp"]==pin(x["proof"])and x["proof"]["identity"]==info
        if rev:assert x["proof"]==read(d/"exam.json")["proof"]
        return
    data=observe(parts,items,witnesses,rev)
    recorded={}
    def order(v):return list(reversed(v))if rev else v
    for a in order(MODES):
        bundles={}
        for p in order(PANELS):
            deck=tasks(i,p)
            table=[None]*len(deck)
            for j in order(range(len(deck))):
                table[j]=chain(parts,[v[1]for v in deck[j]["turns"]],a)
            bundles[p]=table
        print("BRASSKEY",phase,i,a,round(time.monotonic()-t,2),flush=True)
        recorded[a]=bundles
    proof=dict(identity=info,extra=data,probe=recorded)
    assert fingerprint(parts[1].state_dict())==info["receiver"]and fingerprint(parts[-1].state_dict())==info["gate"]
    if rev:assert proof==read(d/"exam.json")["proof"]
    save(loc,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-t))
    guard(h,t)


if __name__=="__main__":
    fit.setup()
    with torch.no_grad():
        for i in sys.argv[4:]:execute(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
