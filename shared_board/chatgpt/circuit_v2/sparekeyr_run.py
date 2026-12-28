"""SPAREKEYR. Direction of demonstration and query. No assistant text or target hints."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sparekeyr_fit as learn
import sparekey_cell as local
import sparekey_run as before
from sparekeyr_fit import (fit,run as previous,cases,old,c,cell,torch,read,save,sha,pin,fingerprint,guard)
from switchplate_run import order,decode,yes,direct,active,regression

ARMS=("control",*learn.ARMS)


def code():
    return dict(learn=pin(learn.code()),rule=pin(before.code()),run=sha(Path(__file__)))


def place(h,i,a):
    if a=="control":return learn.place(h,i,learn.ARMS[0]).parent/a
    return learn.place(h,i,a)


def contact(stack,inputs,prior=None):
    floor,layer,s,net=stack
    if prior is None:
        bank=floor.initial(len(inputs))
        subject=cell.inherited.empty(bank)
    else:bank,subject=prior
    x,obs=local.step(floor,layer,net,bank,s.lines(list(inputs)),subject,"conflict")
    assert x[0].abs().max()<=1.00001 and x[-1][4].abs().max()<=1.00001
    return x,(x[0],x[3]),obs


def trace(stack,block,panel):
    floor,_,s,_=stack
    intro,pre,_=contact(stack,[v[5]for v in block])
    assert all(torch.equal(q,q[::4].repeat_interleave(4,0))for q in pre)
    lines=[v[-1][panel]for v in block]
    opening=active(intro)[:,0]
    demo=torch.zeros_like(opening)
    if panel=="split":
        first,pre,_=contact(stack,[u[0]for u in lines],pre)
        demo=first[-1][5][:,0]>0
        assert all(torch.equal(q,q[::2].repeat_interleave(2,0))for q in pre)
    frozen=fingerprint(pre)
    request=[u[-1]for u in lines]
    at,after,obs=contact(stack,request,pre)
    cover=fingerprint(after)
    later,end,_=contact(stack,[v[7]for v in block],after)
    who=[v[6][0]for v in block]
    other=[v[6][1]for v in block]
    unpack=decode(s,at[1][0])
    right=yes(s,unpack,who)
    wrong=yes(s,unpack,other)
    late=yes(s,decode(s,later[1][0]),other)
    raw=yes(s,decode(s,obs[3]),who).all(1)
    donor=torch.zeros_like(raw)
    swap=torch.zeros_like(raw)
    if panel=="split":
        # Same statement of the question, opposite learned assignment. No target returned.
        assert all(request[q]==request[q^2]and who[q^2]==other[q]for q in range(len(block)))
        sham,idem,copy=contact(stack,request,tuple(v.clone()for v in pre))
        assert fingerprint(idem)==cover and fingerprint(sham[1])==fingerprint(at[1])
        assert torch.equal(copy[3],obs[3])
        alt,_,change=contact(stack,request,(pre[0][torch.arange(len(block))^2],pre[1]))
        donor=yes(s,decode(s,change[3]),other).all(1)
        swap=yes(s,decode(s,alt[1][0]),other).all(1)
    assert frozen==fingerprint(pre)and cover==fingerprint(after)
    on=at[-1][5][:,0]>0
    keep=at[-1][6][:,0]>0
    side=active(later)[:,0]
    triple=right.all(1)
    ask=~on if panel=="quiet"else triple
    good=ask & late[:,2] & ~opening & ~demo & ~side
    result=[]
    for j,z in enumerate(block):
        group,pair,flip,goal,position=z[:5]
        result.append(dict(group=group,flip=flip,goal=goal,panel=panel,deck="seen"if group<12 else "fresh",
            cast=pin(z[5]),request=pin(lines[j]),opening=int(opening[j]),demo=int(demo[j]),opened=int(on[j]),
            kept=int(keep[j]),tool=int(right[j,0]),holder=int(right[j,1]),place=int(right[j,2]),live=int(triple[j]),
            opposite=int(wrong[j].all()),later=int(late[j,2]),unexpected=int(side[j]),whole=int(good[j]),
            raw=int(raw[j]),donor=int(donor[j]),swap=int(swap[j]),response=pin(unpack[j].tolist()),
            pressure=round(float(at[-1][5][j,0])*10000),protection=round(float(at[-1][6][j,0])*10000)))
    return dict(pre=frozen,after=cover,main=fingerprint(at[1]),final=fingerprint(end),data=result)


def challenge(stack,reverse):
    out={}
    s,net=stack[-2:]
    deck=list(cases.cases())
    for j in order(range(0,len(deck),12),reverse):
        batch=deck[j:j+12]
        seen=s.lines([u for p in batch for u in p[2:]])
        read0,keep=net.levels(net(seen)[0])
        for t,(k,b,x,y)in enumerate(batch):
            r,h=read0[2*t:2*t+2].flatten(),keep[2*t:2*t+2].flatten()
            out[j+t]=dict(panel=k,j=b,x=pin(x),y=pin(y),opened=int(r[0]>0),
               rejected=int(r[1]==0),paired=int(r[0]>0 and r[1]==0),hold_yes=int(h[0]>0),hold_no=int(h[1]>0))
    return [out[j]for j in range(len(deck))]


@torch.no_grad()
def run(h,i,resources,a,phase):
    assert phase in ("exam","repeat")
    reverse=phase=="repeat"
    begin=time.monotonic()
    guard(h,begin)
    d=place(h,i,a)
    d.mkdir(exist_ok=True,parents=True)
    dest=d/(phase+".json")
    model,rec=old.start(h,i)if a=="control"else learn.load(h,i,a)
    assert resources[-1]==rec["cfg"]["source"]
    stack=(*resources[:3],model)
    cfg=dict(i=i,arm=a,model=fingerprint(model.state_dict()),file=rec["mark"]["file"],
             source=resources[-1],scripts=code(),deck=c.validate(),older=pin(previous.old.deck()),
             pairs=cases.audit(),engine=str(torch.__version__))
    if dest.exists():
        x=read(dest)
        assert pin(x["proof"])==x["stamp"] and x["proof"]["cfg"]==cfg
        return
    tasks=[(p,j)for p in c.TRIALS for j in range(0,96,24)]
    records={}
    for p,j in order(tasks,reverse):
        records[p,j]=trace(stack,c.deck()[j:j+24],p)
        if j==0:guard(h,begin)
    proof=dict(cfg=cfg,earlier=regression(stack,reverse),challenge=challenge(stack,reverse),results=[records[t]for t in tasks])
    assert cfg["model"]==fingerprint(model.state_dict())
    if reverse:assert proof==read(d/"exam.json")["proof"]
    guard(h,begin)
    stamp=pin(proof)
    save(dest,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-begin))
    print("SPAREKEYR",phase,i,a,len(records),stamp[:14],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    for tag in sys.argv[4:]:
        i=int(tag)
        assert c.validate()==fit.DECK and cases.audit()==learn.DECK
        resources=fit.source(h,out,i)
        for a in order(ARMS,sys.argv[3]=="repeat"):run(h,i,resources,a,sys.argv[3])
