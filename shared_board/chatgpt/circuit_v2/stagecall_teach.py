"""STAGECALL. Return the native request or matched local evidence at the final layer."""
from pathlib import Path
from contextlib import contextmanager
import sys,hashlib,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stagecall_cases as q
from stagecall_cases import c,N,SLOTS
import playhouse_teach as common
from playhouse_teach import (torch,nn,u,ctl,answer,apply_current,serial,parallel,LOSS,PASSES,RATE)
PINS=(
    ("ee2344832afd8b2a49dc34025cb613476de055857f659c6d5a40413d0f88da40",
     "041d8321b975377703ffba3328b91526e705c31bb4acd79d57209c16f8495222"),
    ("473f58a00d59fe4a2b3a9ff4a5b46fd766b09fa167adf82a8ead3ed145b44866",
     "eed6c4ddd3f45dcdf35fca16cc9a22a7d8c7af65da63227134258df710233ce3"),
    ("59ff5614c4335678ac5c61ea436e179ab6fe500ee0ab0f776c033a9c881eed3a",
     "df13c5ab1a3d71945221fb9964fbadb0499ada713969e3f6e94da478cd720688"),
)
WIDTH=128
AMPLITUDE=.75


def link(device):
    t=nn.Linear(WIDTH,640,bias=False,device=device)
    nn.init.zeros_(t.weight)
    return t


def adjust(projection,x,read,arm):
    assert arm in q.ARMS and read.shape==(*x.shape[:-1],WIDTH)
    def rms(t):return (t.square().mean(-1,keepdim=True)+1.e-5).sqrt()
    live=read.abs().sum(-1,keepdim=True).ne(0.)
    local=x[...,:WIDTH].float()
    earlier=read.float()
    mixed=(local/rms(local),earlier/rms(earlier))[q.ARMS.index(arm)]
    extra=projection(mixed).float().tanh()*live
    return x+AMPLITUDE*rms(x)*extra


@contextmanager
def routed(net,arm,cut=False):
    """Local arguments are scoped to one circuit call. No extra mutable history."""
    assert arm in q.ARMS
    if cut:
        yield
        return
    captured=[]
    def listen(layer,args):
        assert not captured and len(args)==1
        captured.append(args[0])
    def add(layer,args):
        x,memory,reset=args
        read=captured.pop()
        return adjust(net.returning,x,read,arm),memory,reset
    one=net.writer.goal.send.register_forward_pre_hook(listen)
    two=net.writer.base.layers[-1].register_forward_pre_hook(add)
    try:
        yield
        assert not captured
    finally:
        one.remove();two.remove()


def packet(i,j,lex,s,device,arm):
    batch,rows,size=q.training(i,j,lex,arm)
    assert len(rows)==len(batch)==N and all(1<=len(v)<=SLOTS for v in batch)
    def grid(j,pad):
        return torch.tensor([x[j]+[pad]*(size-len(x[j]))for x in rows],device=device,dtype=torch.long)
    x,y,g,links=(grid(k,pad)for k,pad in enumerate((0,-100,-100,0)))
    owners=list(itertools.chain.from_iterable([list(row)+[None]*(SLOTS-len(row))for row in batch]))
    seen=s.lines([req[0]if req else "Blank."for req in owners])
    info=tuple(z.to(device)for z in seen)
    a,b=torch.where(y!=-100)
    t=links[a,b]
    assert (t<SLOTS).all()
    marker=[c.pin(batch)]+[c.pin(v)for v in rows]
    return x,(a,b,t,y[a,b],g[a,b]),info,marker


def check_manifest(rows,i,arm):
    course=hashlib.sha256()
    codes=hashlib.sha256()
    for record in rows:
        tag=record["samples"]
        assert len(tag)==N+1
        course.update(tag[0].encode("ascii"))
        for tok in tag[1:]:codes.update(tok.encode("ascii"))
    assert arm in q.ARMS
    assert (course.hexdigest(),codes.hexdigest())==PINS[i-1]


def step(net,part,opt,data,j,arm):
    with routed(net,arm):
        entry=common.step(net,part,opt,data,j,identity=j==1)
    norm=net.returning.weight.grad.norm()
    assert torch.isfinite(norm)and float(norm)>0.
    entry.update(return_grad=float(norm),return_norm=float(net.returning.weight.norm().detach()))
    return entry
