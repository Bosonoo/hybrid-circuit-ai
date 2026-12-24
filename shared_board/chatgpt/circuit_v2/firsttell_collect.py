"""FIRSTTELL. Cache teacher-forced features from the frozen writer, outside the repository."""
from pathlib import Path
from time import monotonic
import sys
import numpy as np
import torch
from torch.nn.functional import cross_entropy
sys.path.insert(0,str(Path(__file__).resolve().parent))
import braidr_run as parent
import braid_train as b
import firsttell_cases as cases
from typeweight_train import align
from braid_train import c,w,fit,data,tokenizer
from braidr_run import tested

COLUMNS=("fixed","base","sense","y","index","both","scale","hint")


def scripts():
    return dict(**b.scripts(),**{k:w.digest(Path(__file__).with_name(k+".py"))for k in
         ("firsttell_cases","firsttell_collect","typeweight_train","braidr_run","inrush_run")})


def site(h,i):
    assert i in (1,2,3)
    out=h/f"v2firsttell{i}"
    out.mkdir(exist_ok=True)
    return out


def pack(tok,lex,cols,visit):
    def ids(s):
        y=[j+8 for j in tok.encode(s).ids]
        assert tok.decode([v-8 for v in y])==s
        return y
    # The index array addresses only labels, never the electrical input.
    t=[0]
    labels=[]
    for j,(q,a,role,kind)in enumerate(visit):
        t.extend([1,*ids(q),3,2])
        response=ids(a)+[3]
        offset=len(t)-1
        t.extend(response)
        weight=torch.ones(len(response))
        if len(response)>1:weight[0]=len(response)-1
        weight=weight/weight.sum()
        if kind==0:
            positions,reason=align(tok,response[:-1],role[0])
            assert positions and reason=="ok"
            weight*=.5
            weight[positions]+=.5/len(positions)
        assert (weight>0).all() and abs(float(weight.sum())-1)<1e-5
        y=[cols[k]for k in response]
        tag=[lex[v]for v in role]if role else [c.V]*3
        labels.append((offset,q,tag,y,weight))
    return t,labels


def grid(tok,lex,cols,rows):
    assert len(rows)==16
    refs={x:j for j,x in enumerate(cols.tolist())}
    pieces=[pack(tok,lex,refs,row)for row in rows]
    x=torch.zeros((16,max(len(t)for t,_ in pieces)),dtype=torch.long)
    active=torch.zeros_like(x,dtype=torch.bool)
    ids=[];turn=[];scale=[];hint=[]
    for k,(t,meta)in enumerate(pieces):
        x[k,:len(t)]=torch.tensor(t)
        for j,(start,_,tag,ans,g)in enumerate(meta):
            active[k,start:start+len(ans)]=True
            hint.append(tag)
            ids.extend(ans)
            turn.extend([3*k+j]*len(ans))
            scale.append(g/48.)
    y=torch.tensor(ids)
    assert torch.equal(cols[y],x.roll(-1,1)[active])
    assert (x[active]==2).sum()==48 and (cols[y]==3).sum()==48
    assert abs(float(torch.cat(scale).sum())-1)<1.e-5
    messages=[[rows[k][j][0]for k in range(16)]for j in range(3)]
    return x,active,messages,dict(index=torch.tensor(turn),y=y,scale=torch.cat(scale),hint=torch.tensor(hint))


def read(net,messages):
    n=len(messages[0])
    old=net.port.net.initial(n)
    mass=old.new_zeros(n)
    signal=[]
    earlier=torch.cat([old.flatten(1),mass[:,None].expand(-1,c.RANK+1)],1)
    for line in messages:
        raw,_,f=c.post.encode(line,net.lex)
        now=net.port.net.hear(raw)
        g,_=net.port.permission(f,None)
        old,view,mass=tested.weights(old,now,g,mass,"normal")
        sig=c.channels(net.port.net,c.propagate(net.port.net,view))
        look,_=net.layer.read(sig)
        values=net.layer.next(look,earlier[:,c.FIELD:c.FIELD+c.RANK])
        earlier,g2=net.intake(earlier,line)
        assert torch.equal(g,g2)and torch.equal(earlier,torch.cat([old.flatten(1),values,mass[:,None]],-1))
        signal.append(sig)
    return torch.stack(signal,1).flatten(0,1)


def features(writer,x,mask,verify=False):
    # Run exactly one token at a time. The mask only controls which results to keep.
    n,T=x.shape
    init=writer.initial(n)
    tail=init
    raw=[]
    fixed=[]
    times=[]
    for q in range(T):
        unit=x[:,q:q+1]
        state=tail
        values,tail=writer.stage(unit,state)
        out=writer.read(values,unit,tail)
        if verify and q in (0,20,53,82):
            again,check=writer(unit,state)
            assert torch.equal(out,again[:,0])
            assert all(torch.equal(a,z)for u,v in zip(tail,check,strict=True)for a,z in zip(u,v,strict=True))
        live=mask[:,q]
        raw.append(values[live])
        fixed.append(out[live])
        times.append(torch.where(live)[0]*T+q)
    order=torch.cat(times).argsort()
    assert torch.equal(torch.cat(times)[order],torch.where(mask.flatten())[0])
    start=x[mask].eq(2)
    feature=writer.interaction.feature(torch.cat(raw)[order],start)
    viewed=torch.cat(fixed)[order]
    cols=writer.interaction.cols
    inside=viewed.index_select(1,cols)
    outside=viewed.index_fill(1,cols,-torch.inf).logsumexp(1,keepdim=True)
    return dict(sense=feature,fixed=inside,base=outside),viewed


def make_batch(fields):
    pos=torch.arange(64).reshape(16,4)[:,:3].flatten()
    buf={k:fields[k]for k in ("fixed","sense","base","y")}
    return buf,pos,fields["index"],fields["both"],None,fields["scale"],fields["hint"]


def verify(net,x,mask,posts,views,fields):
    data=make_batch(fields)
    scores,logits=b.adjust(net.layer,None,data)
    replace=dict(fields,y=fields["y"].roll(1),hint=fields["hint"].roll(1,0),scale=fields["scale"].roll(1))
    out,again=b.adjust(net.layer,None,make_batch(replace))
    assert torch.equal(scores,out) and torch.equal(logits,again)
    later=x.clone()
    later[:,60:]=1
    compare,_=features(net.writer,later[:,:65],mask[:,:65])
    had=mask[:,:65].nonzero()[:,1]<60
    cut=mask.nonzero()[:,1]<60
    for k,v in compare.items():assert torch.equal(v[had],fields[k][cut]),k
    test=read(net,[posts[0],posts[1],posts[0]])
    assert torch.equal(test.view(16,3,*test.shape[1:])[:,:2],fields["both"].view(16,3,*test.shape[1:])[:,:2])
    signal,_=net.layer.read(fields["both"])
    pulse=signal.new_zeros(16,c.RANK)
    traces=[]
    for u in signal.view(16,3,-1).unbind(1):
        pulse=net.layer.next(u,pulse)
        traces.append(pulse)
    h=torch.stack(traces,1).flatten(0,1)[fields["index"]]
    full=views+torch.zeros_like(views).index_copy_(-1,net.layer.cols,net.layer.speak(fields["sense"],h))
    assert torch.equal(scores[:,:-1],full.index_select(1,net.layer.cols))
    orig=cross_entropy(full,net.layer.cols[fields["y"]],reduction="none")
    small=cross_entropy(scores,fields["y"],reduction="none")
    gap=float((orig-small).abs().max())
    assert gap<=.00005
    return dict(labels=1,future=1,identity=1,gap=gap,baseline=parent.freeze(scores))


def generate(net,tok,rows,first):
    x,m,posts,f=grid(tok,net.lex,net.layer.cols,rows)
    both=read(net,posts)
    context,out=features(net.writer,x,m,first)
    f.update(**context,both=both)
    assert set(f)==set(COLUMNS)and all(torch.isfinite(z).all()for z in f.values())
    audit=verify(net,x,m,posts,out,f)if first else {}
    record=dict(audit=audit,seen=parent.freeze(x),posts=w.stamp(posts),labels=parent.freeze(f["y"]),
                replies=len(f["y"]),tape=int((x>0).sum())+len(x),ticks=x.shape[1],
                traces={k:parent.freeze(z)for k,z in f.items()})
    return f,record


@torch.no_grad()
def run(h,i,phase):
    data.check(h)
    start=monotonic()
    assert phase in ("check","collect")
    net,_,_,proof=parent.load(h,i,"twice")
    net.requires_grad_(False).eval()
    tok=tokenizer(h)
    root=site(h,i)
    path=root/(phase+".json")
    assert not path.exists()
    contents=dict(seed=i,policy=proof,files=scripts(),cols=net.layer.cols.tolist(),batches=[])
    if phase=="collect":
        base=w.read(root/"check.json")["proof"]
        assert all(base[k]==v for k,v in contents.items()if k!="batches")
    for j,(sessions,measure) in enumerate(cases.practice(tok,contents["cols"],i)):
        data.free(h)
        sides={}
        for q,rows in zip(cases.DIRECTIONS,sessions,strict=True):
            t,receipt=generate(net,tok,rows,j==0)
            if phase=="collect":
                if j==0:assert receipt==base["batches"][0][q]
                file=root/(q+"_%02d.npz"%j)
                if not file.exists():
                    with file.open("xb")as stream:np.savez(stream,**{k:t[k].numpy()for k in COLUMNS})
                with np.load(file,allow_pickle=False)as z:
                    assert all(torch.equal(torch.from_numpy(z[k]),t[k])for k in COLUMNS)
                receipt["file"]=w.digest(file)
            sides[q]=receipt
        a,b0=sides.values()
        assert a["replies"]==b0["replies"]and a["tape"]==b0["tape"]and a["ticks"]==b0["ticks"]
        contents["batches"].append(dict(**measure,**sides))
        print("FIRSTTELL",i,phase,j,a["ticks"],a["replies"],round(monotonic()-start,1),flush=True)
        if phase=="check":break
    assert w.flat(net)==proof["net"]
    fit.write(path,dict(proof=contents,seconds=monotonic()-start))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
