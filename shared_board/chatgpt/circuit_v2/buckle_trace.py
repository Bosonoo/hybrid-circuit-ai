"""BUCKLE. Post hoc check on the fitted decisions. Never changes an evaluation."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from buckle_fit import (torch,rows,ARMS,B,FIRST,F,ready,guard,parent,pack,exam,course,load,sha,pin,digest,Current)
from report import output

SUBSETS=("ordinary","lessons","after","standard","flipped","bridge","reserved","delay","same","switch")
PROBE=("after","standard","flipped","bridge","reserved","delay","same","switch")


def evaluate(zone,q,prior,change,signs):
    yes=prior+change
    def gap(v):return (v[:,0]-v[:,1])*signs
    def active(v):return ((v[:,0]*signs>0)&(v[:,1]*signs<0))
    def centre(v):return round(float(v.double().median())*10000)
    g=gap(yes)
    both=0
    if zone!="ordinary":
        assert signs.numel()%2==0 and torch.equal(signs[::2],-signs[1::2])
        assert all(u[1:]==v[1:][::-1]for u,v in zip(q[::2],q[1::2],strict=True))
        both=int(active(yes).view(-1,2).all(1).sum())
    old=active(prior)
    new=active(yes)
    return dict(n=len(q),before=int(old.sum()),residual=int(active(change).sum()),net=int(new.sum()),
      pairs=both,rank=int((g>0).sum()),added_rank=int((gap(change)>0).sum()),
      repair=int((~old&new).sum()),lost=int((old&~new).sum()),quiet=int((yes<0.).all(1).sum()),
      double=int((yes>0.).all(1).sum()),old_size=centre(gap(prior).abs()),
      size=centre(gap(change).abs()),gain=centre(gap(change)),margin=centre(g),
      prompts=pin(q),drive=digest((prior,change)))


@torch.no_grad()
def run(home,root,i):
    t=time.monotonic()
    cell,lex,pool,meta=parent(home,root,i)
    held=[v[2:]for v in exam()]
    (test,_),_=pack(lex,held)
    groups=list(rows("fits","buckle"))
    data=[]
    for a in ARMS:
        out=[]
        model,_,fit=load(home,i,a,meta)
        record,=[v for v in groups if v["seed"]==i and v["arm"]==a]
        assert digest(model.state_dict())==record["last"]
        deck=course(i,a.split("_")[0])
        (practice,_),stamp=pack(lex,deck)
        assert stamp==record["tape"]
        for toks in (practice,test):
            first=[];extra=[]
            for chunk in toks.split(B):
                x=F.embedding(chunk,pool)
                live=chunk>=8
                clear=torch.zeros_like(live)
                z,_,_,_=cell.controls(x,live,clear,cell.initial(len(x))[0],"split")
                first.append(cell.read(z)[:,-1].contiguous())
                effect,_=model(x,live,None,clear)
                extra.append(effect[:,-1].contiguous())
            out.append((torch.cat(first),torch.cat(extra)))
        for zone in SUBSETS:
            if zone=="ordinary":
                use=[j for j in range(FIRST)if not deck[j][1]]
            elif zone=="lessons":
                use=[j for j in range(FIRST,len(deck))if deck[j][1]]
                assert len(use)==1536
            else:use=[j for j,r in enumerate(exam())if r[0]==zone]
            active=zone in PROBE
            names=held if active else deck
            seq=[names[j]for j in use]
            signs=torch.tensor([0 if not u else (1 if text.index(u)<text.index(v)else -1)for text,u,v in seq])
            if active:assert len(seq)==192 and not signs.eq(0).any()
            p,e=out[int(active)]
            result=evaluate(zone,seq,p[use],e[use],signs)
            data.append(dict(seed=i,arm=a,panel=zone,net_hash=record["last"],script=sha(Path(__file__)),**result))
        guard(home,t)
    return data


def verify(raw):
    panels={(t["seed"],t["arm"],t["panel"]):t for t in rows("panels","buckle")}
    active=[(r["seed"],r["arm"],r["panel"]) for r in raw]
    assert len(set(active))==len(raw)==len(SUBSETS)*len(ARMS)*3
    for r,k in zip(raw,active,strict=True):
        assert r["net"]==r["before"]+r["repair"]-r["lost"]
        if k[-1]in PROBE:assert panels[k]["read"]==r["net"]
        if k[-1]=="lessons"or k[1]=="weave_bind":
            print(*(r[g]for g in "seed arm panel n before residual net pairs rank added_rank quiet double old_size size gain margin".split()))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if len(sys.argv)>1:
        ready()
        results=[v for i in (1,2,3)for v in run(Path(sys.argv[1]),Path(sys.argv[2]),i)]
        verify(results)
        output("buckle_trace_001.csv",results)
        assert results==list(rows("trace","buckle"))
    verify(list(rows("trace","buckle")))
