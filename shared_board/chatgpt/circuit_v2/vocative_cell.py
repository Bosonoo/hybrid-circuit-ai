"""VOCATIVE. Measure the writer before any decision or answer. Frozen examiner probes."""
from pathlib import Path
import sys,time,math,shutil,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pilothouse_pack as src
import prompter_cell as head
import dialect_cases as decks
import cueframe_cases as old
import ballotbox_cell as ballot
from pilothouse_pack import pin,torch,read,save,sha,setup,fingerprint,identity
from quarry_teach import voltage
from foyer_teach import routed
from torch.nn import functional as F

ROOT="v2vocative29"
ARMS=("sweep","input","middle","late")
STATES=(1024,4096)
EXTRA="9ad7d19989096035e5b07061012df677866adfe1b1dbc5007b2521667e341883"
BASIS=436541
BATCH=32
ATOL=.002


def folder(h,i):
    d=h/ROOT/str(i)
    assert h.is_dir()and h.resolve()==h and i in (1,2,3)and d.resolve()==d
    assert not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(d,t,add=0):
    assert time.monotonic()-t<3600 and shutil.disk_usage(d).free>17*2**30+add
    assert sum(p.stat().st_size for p in d.glob("*")if p.is_file())+add<=2**31


def code():
    modules=(head,decks,old,ballot,src)
    a={v.__name__:sha(Path(v.__file__))for v in modules}
    return dict(parents=pin(src.code()),cell=sha(Path(__file__)),modules=pin(a))


def basis():
    gen=torch.Generator().manual_seed(BASIS)
    q,_=torch.linalg.qr(torch.randn(640,96,generator=gen),mode="reduced")
    assert (q.T@q-torch.eye(96)).abs().max()<2.e-6
    return q.contiguous()


def align(lex,text):
    # Index only the current run's last piece, in the original string including case.
    packed=lex.t.encode(text)
    raw=lex.ids(text)
    assert raw==tuple(8+k for k in packed.ids)
    offsets=packed.offsets
    result=[]
    for m in re.finditer("[A-Za-z]+",text):
        j=next(j for j,(a,b)in enumerate(offsets)if a<m.end()<=b)
        assert not re.search("[A-Za-z]",text[m.end():offsets[j][1]])
        result.append(j+2)
    assert 1<=len(result)<=52 and all(a<b for a,b in zip(result,result[1:]))
    return [0,1,*raw,3],result


def pad(rows,width):
    assert len(rows)>0 and min(len(row)for row in rows)>0
    assert max(map(len,rows))<=width
    return torch.tensor([row+[0]*(width-len(row))for row in rows],dtype=torch.long)


def rms(x,mask):
    y=F.normalize(x,dim=-1,eps=1.e-8)*math.sqrt(96)
    y=y*mask[:,:,None]
    assert torch.isfinite(y).all()and (y.square().mean(-1)-mask.float()).abs().max()<1.e-5
    return y


def line(core,x,state=None):
    # The normal author receives zero extra outgoing drive while hearing an owner turn.
    received=[]
    def hook(_,args,y):received.append(y[0])
    mid=core.base.layers[5].register_forward_hook(hook)
    try:
        u,s,v=voltage(core,x,torch.zeros(*x.shape,640),12,state)
    finally:mid.remove()
    a,=received
    assert a.shape==v.shape==(*x.shape,640)
    return (core.embedding(x),a,v),s,u


@torch.no_grad()
def extract(author,project,strings):
    raw,pos=zip(*(align(author.lex,s)for s in strings),strict=True)
    x=pad(raw,max(map(len,raw)))
    where=pad(pos,max(map(len,pos)))
    body,_,valid=author.surface.lines(strings)
    assert torch.equal(valid,where>0)
    cues=torch.cat((body,body.new_zeros(*valid.shape,1)),2)
    layer=author.net.threader.layer
    sweep=ballot.views(layer,body,valid)[0][0]
    with routed(author.net,"slow"):
        all_volts,_,_=line(author.net.writer,x)
    def one(v):
        piece=v.gather(1,where[:,:,None].expand(-1,-1,640))
        return rms(piece@project,valid)
    values=torch.stack([rms(sweep,valid),*map(one,all_volts)])
    assert values.shape==(4,*valid.shape,96)and cues.shape==(*valid.shape,40)
    return (cues,values,valid),sum(map(len,raw)),x.numel()


def observed(sample,arm):
    cues,x,valid=sample
    value=torch.cat((cues,x[ARMS.index(arm)]),2)
    return value,None,valid


def fresh(i):
    torch.manual_seed(194983+i*557)
    m=head.Phrase("close")
    assert sum(p.numel()for p in m.parameters())==7047
    return m


def check(h,i):
    d=folder(h,i)
    begin=time.monotonic()
    actor,meta=src.load(h,i,"joint")
    s=identity(actor)
    p=basis()
    author=actor.author
    net=author.net
    text='I kept the instruction "reply." I discarded the instruction "stop."'
    u='I kept the instruction "reply." I discarded the instruction "stop writing."'
    one=align(author.lex,text)
    x=torch.tensor([one[0]])
    t0=time.monotonic()
    with torch.no_grad(),routed(net,"slow"):
        values,last,raw=line(net.writer,x)
        plain,tail=net.writer(x)
        assert torch.equal(raw,plain)and fingerprint(tail)==fingerprint(last)
        saved=[]
        prev=None
        for k in range(x.size(1)):
            currents,prev,scores=line(net.writer,x[:,k:k+1],prev)
            saved.append((*currents,scores))
        reference=[torch.cat(v,1) for v in zip(*saved,strict=True)]
        errors=[float((a-b).abs().max())for a,b in zip((*values,raw),reference,strict=True)]
        errors.extend(float((a-b).abs().max())for v,z in zip(last,prev,strict=True)for a,b in zip(v,z,strict=True))
        assert max(errors)<=ATOL,max(errors)
        # Same initial letters, different endings. Padding can only occur in later positions.
        twin=align(author.lex,u)[0]
        cut=next(j for j,(a,b)in enumerate(zip(one[0],twin))if a!=b)
        v,_,_=line(net.writer,pad([one[0],twin],max(len(one[0]),len(twin))))
        assert cut>=8 and all(torch.equal(t[0,:cut],t[1,:cut])for t in v)
    serial=time.monotonic()-t0
    examples=[v[0]for v in old.group(i,0)[0][0]]
    start=time.monotonic()
    data,n,t=extract(author,p,examples)
    seconds=time.monotonic()-start
    models=[fresh(i)for _ in ARMS]
    assert len({fingerprint(m.state_dict())for m in models})==1
    for a,m in zip(ARMS,models,strict=True):
        score=m(observed(data,a))[0]
        assert score.shape==(BATCH,4)and score.isfinite().all()
        loss=-score[:,0].mean()
        loss.backward()
        assert torch.isfinite(m.local.weight.grad).all()and m.local.weight.grad.norm()>0
    again=extract(author,p,examples)[0]
    assert fingerprint(data)==fingerprint(again)
    assert identity(actor)==s
    cfg=dict(code=code(),seed=i,author=s,package=meta["sha"],project=fingerprint(p),sig=fingerprint(data),
             origin=fingerprint(models[0].state_dict()),n=n,t=t,cut=cut,maxerror=math.ceil(max(errors)*1.e9))
    proof=d/"check.json"
    if not proof.exists():save(proof,dict(cfg=cfg,seconds=seconds,serial=serial))
    assert read(proof)["cfg"]==cfg
    guard(d,begin)
    print("VOCATIVE",i,"serial",max(errors),"prefix",cut,"tick/padded",n,t,"seconds",round(seconds,4),flush=True)


if __name__=="__main__":
    setup()
    for i in sys.argv[2:]:check(Path(sys.argv[1]),int(i))
