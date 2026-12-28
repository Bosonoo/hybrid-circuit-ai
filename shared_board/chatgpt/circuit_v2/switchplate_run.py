"""SWITCHPLATE. Trace the association contacts from real owner messages, no answer prefix."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import switchplate_fit as fit
import promptbook_cases as old
from switchplate_fit import c,cell,torch,sha,pin,fingerprint,read,save,ARMS,DECK

CUTS=("base","read","hold","both","sham","pooled","swap","single")
WIDTH=cell.WIDTH


def code():
    return {**fit.code(),"switchplate_run":sha(Path(__file__)),
            "promptbook_cases":sha(Path(old.__file__))}


def order(values,reverse):
    return tuple(values)[::-1]if reverse else tuple(values)


def decode(s,signal):
    # Require a unique top spelling. Claims refer only to the contact, never to free speech.
    scores=signal@s.book.T
    two,ix=scores.topk(2)
    return ix[:,:,0].masked_fill(two[:,:,0]<=two[:,:,1]+1.e-6,-1).reshape(len(signal),3,WIDTH)


def yes(s,x,roles):
    target=s.desired([w for row in roles for w in row])
    assert target[:,WIDTH:].eq(-100).all()
    target=target[:,:WIDTH].reshape(len(x),3,-1)
    return (x.eq(target)|target.eq(-100)).all(-1)


def direct(floor,s,bank,roles):
    # Examiner probe only, never returned to the model.
    signal=cell.apply(floor,bank,torch.stack([s.word(r[0])[32:]for r in roles]))
    return yes(s,decode(s,signal),roles)


def active(x):return (x[-1][5]>0.)|(x[-1][6]>0.)


def contact(stack,inputs,earlier=None,mode="both"):
    floor,layer,s,net=stack
    if earlier is None:
        bank=floor.initial(len(inputs))
        subject=cell.inherited.empty(bank)
    else:bank,subject=earlier
    x=cell.step(floor,layer,net,bank,s.lines(list(inputs)),subject,mode)
    assert x[0].abs().max()<=1.00001 and x[-1][4].abs().max()<=1.00001
    return x,(x[0],x[3])


def regression(stack,reverse):
    # Check every old message, including origins and later turns. No cuts on those.
    data=old.deck()
    queued=[(j,0,opening)for j,(opening,_,_,_)in enumerate(data)]
    queued.extend((j,k+1,r)for j,(_,_,group,_)in enumerate(data)for k,(r,_)in enumerate(group))
    queued.extend((j,10,t)for j,(_,_,_,t)in enumerate(data))
    n=len(queued)
    assert n==24*11
    table={}
    for j in order(range(0,n,24),reverse):
        group=queued[j:j+24]
        seen=stack[2].lines([z[-1]for z in group])
        route=stack[-1](seen)[0]
        r,h=stack[-1].levels(route)
        for (k,b,line),a,v in zip(group,r.flatten(),h.flatten(),strict=True):
            table[k,b]=dict(j=k,position=b,line=pin(line),use=int(a>0),hold=int(v>0))
    return [table[k]for k in sorted(table)]


def trace(stack,block,panel,mode):
    floor,_,s,_=stack
    inherited=mode if mode in ("base","read","hold")else "both"
    intro,pre=contact(stack,[v[5]for v in block],None,inherited)
    assert all(torch.equal(q,q[::4].repeat_interleave(4,0))for q in pre)
    lines=[v[-1][panel]for v in block]
    extra=active(intro)
    if panel=="split":
        first,pre=contact(stack,[u[0]for u in lines],pre,inherited)
        extra=extra|(first[-1][5]>0.)
    guard=fingerprint(pre)
    at,after=contact(stack,[u[-1]for u in lines],pre,mode)
    cover=fingerprint(after)
    later,end=contact(stack,[v[7]for v in block],after,inherited)
    assert guard==fingerprint(pre)and cover==fingerprint(after)
    who=[v[6][0]for v in block]
    other=[v[6][1]for v in block]
    unpack=decode(s,at[1][0])
    right=yes(s,unpack,who)
    wrong=yes(s,unpack,other)
    before=direct(floor,s,pre[0],who)
    post=direct(floor,s,after[0],other)
    late=yes(s,decode(s,later[1][0]),other)
    on=at[-1][5][:,0]>0
    keep=at[-1][6][:,0]>0
    origin=extra[:,0]
    side=active(later)[:,0]
    triple=right.all(1)
    ask=~on if panel=="quiet"else triple
    good=ask & late[:,2] & ~origin & ~side
    result=[]
    for j,z in enumerate(block):
        group,pair,flip,goal,position=z[:5]
        result.append(dict(group=group,flip=flip,goal=goal,panel=panel,deck="seen"if group<12 else "fresh",
            arm=mode,cast=pin(z[5]),request=pin(lines[j]),earlier=int(origin[j]),opened=int(on[j]),kept=int(keep[j]),
            original_holder=int(before[j,1]),original_place=int(before[j,2]),switch=int(right[j,0]),
            holder=int(right[j,1]),place=int(right[j,2]),correct=int(triple[j]),opposite=int(wrong[j].all()),
            later_holder=int(post[j,1]),later_place=int(post[j,2]),later=int(late[j,2]),unexpected=int(side[j]),
            whole=int(good[j]),response=pin(unpack[j].tolist()),selected=int(at[-1][3][j].argmax()),
            pressure=round(float(at[-1][5][j,0])*10000),protection=round(float(at[-1][6][j,0])*10000)))
    return dict(pre=guard,after=cover,main=fingerprint(at[1]),final=fingerprint(end),data=result)


def practice(stack):
    floor,layer,s,_=stack
    probes=[]
    for j in range(1,129):
        if c.world.LESSONS[(j-1)%8]!="act":continue
        b=list(c.world.course(1,j,"vary"))
        intro,pre=contact(stack,[r[0][0]for r in b],None,"base")
        x,after=contact(stack,[r[1][0]for r in b],pre,"base")
        people=[r[1][3]for r in b]
        exact=yes(s,decode(s,x[1][0]),people)
        start=direct(floor,s,pre[0],people)
        end=direct(floor,s,after[0],people)
        probes.append(torch.cat((exact,exact.all(1,True),start[:,1:],end[:,1:]),1))
    counts=torch.cat(probes).sum(0).tolist()
    assert counts==[2,51,58,2,128,128,23,51],counts
    return counts


@torch.no_grad()
def run(h,i,resources,a,phase):
    assert phase in ("exam","repeat")
    reverse=phase=="repeat"
    begin=time.monotonic()
    d=fit.place(h,i,a)
    dest=d/(phase+".json")
    model,rec=fit.load(h,i,a)
    assert resources[-1]==rec["cfg"]["source"]
    stack=(*resources[:3],model)
    cfg=dict(i=i,arm=a,model=rec["mark"]["hash"],source=resources[-1],scripts=code(),
             deck=DECK,older=pin(old.deck()),engine=str(torch.__version__))
    if dest.exists():
        x=read(dest)
        assert pin(x["proof"])==x["stamp"] and x["proof"]["cfg"]==cfg
        return
    active0=regression(stack,reverse)
    modes=CUTS if a=="guide"else ("both",)
    tasks=[]
    for panel in c.TRIALS:
        applicable=modes if panel in ("ask","act")else [m for m in modes if m in ("base","both")]
        for mode in applicable:
            for j in range(0,96,24):tasks.append((panel,mode,j))
    records={}
    for p,m,j in order(tasks,reverse):
        block=c.deck()[j:j+24]
        record=trace(stack,block,p,m)
        records[p,m,j]=record
        if j==0:fit.check(h,begin)
    control=practice(stack)if a=="guide"and i==1 else []
    proof=dict(cfg=cfg,earlier=active0,local=control,results=[records[t]for t in tasks])
    if reverse:assert proof==read(d/"exam.json")["proof"]
    fit.check(h,begin)
    stamp=pin(proof)
    save(dest,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-begin))
    print("SWITCHPLATE",phase,i,a,len(records),stamp[:14],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    for tag in sys.argv[4:]:
        i=int(tag)
        assert c.validate()==DECK
        resources=fit.source(h,out,i)
        for a in order(ARMS,sys.argv[3]=="repeat"):run(h,i,resources,a,sys.argv[3])
