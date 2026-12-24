"""DOGEAR. Synthetic practice for the single inspection current, evaluation in the real simulator."""
from pathlib import Path
from time import monotonic
import sys,json,hashlib
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent))
import dogear_cell as d
from flyloop_exam import seal


def root(h,i):
    return h/("v2dogear"+str(i))


def scripts():
    return {k:seal(Path(__file__).with_name(k+".py").read_bytes()) for k in
            ("dogear_fit","dogear_cell","flyloop_exam")}


def batch(i,j):
    g=np.random.default_rng(571079+11009*i+j)
    s=(8,64)
    def coin(rate=.5):
        return g.random(s)<rate
    def length():
        return np.where(coin(.13),0,np.where(coin(),g.integers(1,60,s),g.integers(65,225,s)))
    earlier=length()
    recent=length()
    asks=coin(.65)
    text=asks&coin(.90)
    many=text&coin()
    same=text&coin(.74)
    ok=many&same&coin(.91)
    button=coin(.78)
    x=np.stack([asks,text,many,same,ok,recent/256.,earlier/256.,button],-1)
    y=asks&button&~ok&(earlier>=64)
    return torch.tensor(x,dtype=torch.float32),torch.tensor(y,dtype=torch.long)


def save(p,t):
    with p.open("x",encoding="utf8",newline="\n") as fd:
        json.dump(t,fd,sort_keys=True,allow_nan=False,separators=(",",":"))


def stamp(m):
    return seal(*m.parameters())


def go(m,x,h=None):
    if h is None:h=x.new_zeros((x.shape[1],m.width))
    out=[]
    for event in x.unbind():
        h,s=m(h,event)
        out.append(s)
    return h,torch.stack(out)


def update(m,opt,i,j):
    x,y=batch(i,j)
    opt.zero_grad(set_to_none=True)
    h,out=go(m,x)
    loss=nn.functional.cross_entropy(out.flatten(0,1),y.flatten())
    loss.backward()
    size=nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(step=j,hash=seal(x,y),right=int((out.argmax(-1)==y).sum()),
                norm=float(size),loss=float(loss.detach()),state=seal(h,out),final=stamp(m))


def run(h,i,repeat):
    p=root(h,i)
    p.mkdir(exist_ok=True)
    report=p/("repeat.json" if repeat else "fit.json")
    earlier=json.loads((p/"fit.json").read_bytes()) if repeat else None
    record=dict(scripts=scripts(),seed=i,fits={},version=str(torch.__version__))
    for k in (reversed(d.KINDS) if repeat else d.KINDS):
        start=monotonic()
        m=d.make(i,k)
        first=stamp(m)
        opt=torch.optim.Adam(m.parameters(),lr=.008,foreach=False)
        mid=p/(k+"_100.pt")
        dest=p/(k+".f32")
        if repeat:
            prior=earlier["fits"][k]
            assert prior["middle"]==seal(mid.read_bytes())
        trace=[]
        for j in range(1,513):
            point=update(m,opt,i,j)
            trace.append(point)
            if j==100:
                x,y=batch(i,711777)
                with torch.no_grad():
                    carried=go(m,x[:5])[0]
                    v=go(m,x[5:],carried)
                    continued=seal(*v)
                    assert torch.equal(v[1],go(m,x)[1][5:])
                if not repeat:
                    with mid.open("xb") as out:
                        torch.save(dict(net=m.state_dict(),opt=opt.state_dict(),step=j,carry=carried,
                                        remain=x[5:],rng=torch.get_rng_state()),out)
                else:
                    checkpoint=torch.load(mid,map_location="cpu",weights_only=True)
                    assert checkpoint["step"]==100
                    mm=d.make(i,k)
                    mm.load_state_dict(checkpoint["net"])
                    oo=torch.optim.Adam(mm.parameters(),lr=.008,foreach=False)
                    oo.load_state_dict(checkpoint["opt"])
                    torch.set_rng_state(checkpoint["rng"])
                    assert seal(*go(mm,checkpoint["remain"],checkpoint["carry"]))==continued
                    for r in range(101,111):
                        assert update(mm,oo,i,r)==prior["trace"][r-1]
        params=nn.utils.parameters_to_vector(m.parameters()).detach().numpy().astype("<f4").tobytes()
        if repeat:assert dest.read_bytes()==params
        else:
            with dest.open("xb") as out:out.write(params)
        record["fits"][k]=dict(trace=trace,start=first,final=stamp(m),n=m.n,width=m.width,
            middle=seal(mid.read_bytes()),resume=continued,weights=seal(params))
        print("DOGEAR",i,k,"repeat" if repeat else "fit",round(monotonic()-start,2),flush=True)
    assert [u["hash"] for u in record["fits"]["rc"]["trace"]]==[u["hash"] for u in record["fits"]["gru"]["trace"]]
    if repeat:assert record==earlier
    save(report,record)


def attach(h,i,k,net):
    p=root(h,i)
    proof=json.loads((p/"fit.json").read_bytes())
    assert proof==json.loads((p/"repeat.json").read_bytes())
    assert proof["scripts"]==scripts() and proof["seed"]==i
    info=proof["fits"][k]
    m=d.make(i,k)
    raw=(p/(k+".f32")).read_bytes()
    assert seal(raw)==info["weights"] and m.n==info["n"]
    nn.utils.vector_to_parameters(torch.from_numpy(np.frombuffer(raw,"<f4").copy()),m.parameters())
    assert stamp(m)==info["final"]
    net.dog=m.eval().requires_grad_(False)
    net.dog_control="normal"
    return seal((p/"repeat.json").read_bytes())


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert sys.argv[3] in ("fit","repeat") and not sys.flags.optimize
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]=="repeat")
