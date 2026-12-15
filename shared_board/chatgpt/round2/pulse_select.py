"""PWX. Temporarily silence the contributions of individual links in PW1 or PW1R."""
from pathlib import Path
from contextlib import contextmanager
import argparse
import sys
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))

from pulse_edits import (Codec,NAMES,STEPS,FACTORY,State,material,QUESTIONS,setup,list_hash,
                         checked,answer,pack,WORK,save_json,clock)
from pulse_local import change
from lessons import HERE,load_json

METHODS = ("one_in","one_out","drop_in","drop_out","top_in","top_out","rand_in","rand_out","self")
MODES = ("full",)+tuple(part+"_"+key for part in ("ask","edit") for key in METHODS)
EDIT = {"A":21,"B":3,"U":21}
SIZE = 48


def withdraw(x,method,group,rng):
    # Rows are receivers and columns are senders. Return the signed
    # sum to subtract, keeping all of the diagonal in the ordinary step.
    b,n,_ = x.shape
    if method=="full":
        return torch.zeros_like(x[:,:,0])
    rest = x.clone()
    rest.diagonal(dim1=1,dim2=2).zero_()
    if method=="self":
        return rest.sum(-1)
    key,side = method.split("_")
    dim = 2 if side=="in" else 1
    assert side in ("in","out") and key in ("one","drop","top","rand")
    k = 1 if key in ("one","drop") else round(.1*(n-1))
    if key=="rand":
        assert b%group==0
        score = torch.rand((b//group,n,n),device=x.device,generator=rng)
    else:
        score = x.abs()
    score.diagonal(dim1=1,dim2=2).fill_(-1.)
    index = score.topk(k,dim=dim,sorted=False).indices
    if key=="rand":
        index = index.repeat_interleave(group,dim=0)
    if key=="drop":
        return torch.zeros_like(x).scatter_(dim,index,x.gather(dim,index)).sum(-1)
    return rest.scatter_(dim,index,0.).sum(-1)


def previous(core,m,target,v,sensor,sent):
    u = (4.*(target-v)).tanh()
    if hasattr(core,"sensitivity"):
        assert not core.flat
        return change(u,sensor,sent,m,core.sensitivity,False)
    event = .42*u.unsqueeze(2)*u.unsqueeze(1)
    return .995*(1.-event.abs())*m+event


def partial(net,v,m,x,p,method,group,rng):
    core = net.pulsecore
    if net.family=="C":
        keep,gain,div,fixed,variable = p
        sent = (gain*v).tanh()
        coeff = fixed+variable*m if net.live else fixed
        paths = coeff*sent[:,None,:]
        recurrent = (torch.bmm(coeff,sent.unsqueeze(2)).squeeze(2)
                     if net.live else sent @ fixed.T)
        target = x*div+recurrent-withdraw(paths,method,group,rng)
        z = keep*v+(1.-keep)*target
        return z,previous(core,m,target,v,x,sent) if net.live else m
    if not net.live:
        r = core.rnn
        i,j,k = F.linear(x,r.weight_ih_l0,r.bias_ih_l0).chunk(3,-1)
        h,g,a = F.linear(v,r.weight_hh_l0,r.bias_hh_l0).chunk(3,-1)
        reset = (i+h).sigmoid()
        paths = reset[:,:,None]*r.weight_hh_l0.chunk(3)[2]*v[:,None,:]
        target = (k+reset*a-withdraw(paths,method,group,rng)).tanh()
        return torch.lerp(target,v,(j+g).sigmoid()),m
    wx,wh,gain = p
    i,j,k = F.linear(x,wx,core.offset).chunk(3,1)
    r,z,h = F.linear(v,wh).chunk(3,1)
    reset = (i+r).sigmoid()
    keep = (j+z).sigmoid()
    sent = (3.*v).tanh()
    memory = torch.bmm(m,sent.unsqueeze(2)).squeeze(2)
    paths = reset[:,:,None]*(wh.chunk(3)[2]*v[:,None,:]+gain[None,:,None]*m*sent[:,None,:])
    target = (k+reset*(h+core.inside+gain*memory)-withdraw(paths,method,group,rng)).tanh()
    own = (k-core.offset[2*core.width:]).tanh()
    return keep*v+(1.-keep)*target,previous(core,m,target,v,own,sent)


@contextmanager
def restrict(net,method,start,length,total,group,salt,device):
    # Salt does not depend on the model or the answer. Rank proposals
    # are paired across questions, picture variants and both directions.
    rng = torch.Generator(device=device).manual_seed(salt)
    count = 0
    step = net.step
    assert "step" not in net.__dict__ and start>=0 and start+length<=total
    def intercept(v,m,x,p):
        nonlocal count
        tick = count
        count += 1
        if start<=tick<start+length:
            return partial(net,v,m,x,p,method,group,rng)
        return step(v,m,x,p)
    net.step = intercept
    try:
        yield
        assert count==total
    finally:
        del net.step


@torch.inference_mode()
def run(net,codec,key,data,seed,device,reference=None,test=False):
    items = {mode:[] for mode in MODES}
    records = []
    params = net.physical()
    q = torch.tensor([codec.question(x) for x in QUESTIONS],device=device)
    request = q.repeat(SIZE,1).unsqueeze(1)
    assert not net.probe and data["x"].shape[1]==24
    # Positions are independently checked against the generated text.
    for j in range(24):
        prefix = codec.question("No, my dog's name is Rex.")[:3]
        a = (data["x"][:,j,:3]==torch.tensor(prefix)).all(-1)
        assert a.all() if j in (EDIT[key],EDIT[key]+1) else not a.any()
    def reply(state):
        expanded = State(*(z.repeat_interleave(4,0) for z in state))
        latent,_ = net.listen(request,expanded,params)
        words = net.reply(latent,params[2])[:,0]
        assert words.isfinite().all()
        return [answer(codec,y) for y in words.argmax(-1).tolist()]
    for i,batch in enumerate(data["x"].split(SIZE)):
        x = batch.to(device)
        assert len(x)==SIZE and x[:,:,0].all()
        salt = 851970+seed*1000+list(EDIT).index(key)*100+i
        state = net.listen(x,params=params)[1]
        stamp = list_hash(state)
        records.append(stamp)
        baseline = reply(state)
        items["full"].extend(baseline)
        for method in METHODS+(("full",) if test else ()):
            with restrict(net,method,0,4,4,16,salt,device):
                ask = reply(state)
            with restrict(net,method,4*EDIT[key],8,96,4,salt+50000,device):
                alt = net.listen(x,params=params)[1]
            edit = reply(alt)
            if method=="full":
                assert ask==edit==baseline and list_hash(alt)==stamp
            else:
                items["ask_"+method].extend(ask)
                items["edit_"+method].extend(edit)
        assert stamp==list_hash(state)
        if test:
            break
    answers = {k:pack(v) for k,v in items.items()}
    if reference is not None:
        assert data["inputs"]==reference["inputs"] and records==reference["states"]
        assert answers["full"]==reference["answers"]["full"]
    return dict(inputs=data["inputs"],states=records,answers=answers)


@torch.inference_mode()
def check(device):
    for n in (58,80):
        a = torch.arange(1,n*n+1,device=device,dtype=torch.float64).view(n,n)
        a[::2,:] = -a[::2,:]
        a.diagonal().fill_(1.e6)
        x = a[None].expand(8,n,n)
        sides = torch.eye(n,dtype=torch.bool,device=device)
        outside = a.masked_fill(sides,0.)
        for method in METHODS:
            rng = torch.Generator(device=device).manual_seed(31)
            discarded = withdraw(x,method,4,rng)
            if method.startswith("rand"):
                assert torch.equal(discarded[0],discarded[3])
                assert torch.equal(discarded[4],discarded[7])
                assert not torch.equal(discarded[0],discarded[4])
                continue
            expected = outside.clone()
            if method!="self":
                src = outside if method.endswith("in") else outside.T
                out = expected if method.endswith("in") else expected.T
                k = round(.1*(n-1)) if method.startswith("top") else 1
                for j,row in enumerate(src.cpu().tolist()):
                    selected = sorted(range(n),key=lambda i:abs(row[i]),reverse=True)[:k]
                    out[j,selected] = 0.
                if method.startswith("drop"):
                    expected = outside-expected
            assert torch.equal(discarded,expected.sum(1)[None].expand(8,-1))
    c = Codec()
    for s in (1,2,3):
        data = material(c,s)
    for factory in FACTORY.values():
        for name in ("C3","F3","G3","P3"):
            net = factory(name).eval().to(device)
            for key in ("A","B","U"):
                run(net,c,key,data[key],3,device,test=True)
    print("Positions, sender and receiver cuts, grouped random masks and unaltered replay checked",device)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names",nargs="+",choices=(*NAMES,"check"))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--source",choices=tuple(FACTORY),default="PW1")
    opt = parser.parse_args()
    setup()
    if opt.names==["check"]:
        check(opt.device)
    else:
        codec = Codec()
        books = {}
        for n in opt.names:
            tag = opt.source
            seed = int(n[1])
            if seed not in books:
                books[seed] = material(codec,seed)
            earlier = load_json(HERE/"results"/"PWE"/f"PWE_{tag}_{n}_result.json")
            net,_,m = checked(n,codec,opt.device,tag,FACTORY[tag],STEPS)
            assert m==earlier["meta"]
            rows = {k:run(net,codec,k,data,seed,opt.device,earlier["panels"][k])
                    for k,data in books[seed].items()}
            save_json(WORK/f"PWX_{tag}_{n}_result.json",dict(meta=m,panels=rows),compact=True)
            print(clock(),tag,n,"route restrictions recorded",flush=True)
