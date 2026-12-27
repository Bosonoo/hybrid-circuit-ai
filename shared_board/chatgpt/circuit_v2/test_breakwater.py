"""Offline numeric checks for BREAKWATER. No data or accelerators required."""
import sys,types,hashlib,math,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import breakwater_core as k
import breakwater_rule as r
import breakwater_pack as p
import breakwater_fit as train
import breakwater_run as run
import breakwater_worker as worker


def clip():
    torch.manual_seed(1937)
    worst=0.
    for scale in (0.,1e-10,1e-6,3e-5,.00012,.01,.4,1.,5.,1000.):
        for dtype in (torch.float32,torch.float64):
            shape=((8,7),(2,31),(2,),(5,19,2))
            base=[torch.randn(x,dtype=dtype)*scale for x in shape]
            def build():
                z=[torch.nn.Parameter(torch.ones_like(v))for v in base]
                for item,vec in zip(z,base):item.grad=vec.clone()
                return z
            a,b=build(),build()
            n=torch.nn.utils.clip_grad_norm_(a,1.,foreach=False)
            ref=torch.nn.utils.clip_grad_norm_(b,r.LOW,foreach=False)
            got=k.ratio(n,r.LOW)
            assert ref==n and 0<got<=1
            torch._foreach_mul_([v.grad for v in a],got)
            for x,y in zip(a,b):
                torch.testing.assert_close(x.grad,y.grad,rtol=5e-7,atol=1e-10)
                worst=max(worst,float((x.grad-y.grad).abs().max()))
    return worst


def compare(arm,first):
    # An actual AdamW update of toy gradients at a clock boundary. Compare
    # with an independently clipped direct update under the same schedule.
    torch.manual_seed(381)
    items=[torch.randn(4,4)for j in range(3)]
    def build():
        layers=[torch.nn.Parameter(x.clone())for x in items]
        for x in layers:x.grad=torch.zeros_like(x)
        return layers,torch.optim.AdamW(layers,lr=.0003,weight_decay=2.,foreach=False)
    params,opt=build()
    ref,second=build()
    stats=torch.zeros(3)
    def replay():
        for m,b in zip(params,ref):
            m.grad.copy_(torch.randn_like(m))
            b.grad.copy_(m.grad)
        stats[1]=torch.nn.utils.clip_grad_norm_(params,1.,foreach=False)
    ns=types.SimpleNamespace
    fake=ns(at=first,arm=arm,part=params,opt=opt,stats=stats,refs=[v.grad for v in params],graph=ns(replay=replay))
    for j in range(first+1,first+5):
        k.Course.step(fake)
        assert fake.at==j
        cap,eta=r.schedule(arm,j)
        assert opt.param_groups[0]["lr"]==eta
        second.param_groups[0]["lr"]=eta
        torch.nn.utils.clip_grad_norm_(ref,cap,foreach=False)
        second.step()
        for x,y in zip(params,ref):torch.testing.assert_close(x,y,rtol=1e-6,atol=1e-7)


def main():
    assert p.END==48000 and p.SAVES==run.SAVES==train.SAVES==worker.SAVES
    assert set(p.scripts())=={n+".py"for n in p.SCRIPTS}
    for arm in r.ARMS:
        for j in (7998,31998,47996):compare(arm,j)
        eps=[r.schedule(arm,q)for q in range(1,r.END+1)]
        assert eps[:8000]==[(1.,.0003)]*8000
        assert all(x[0]==(r.LOW if arm in ("tight","joint")else 1.)for x in eps[8000:])
        assert all(x[1]==.0003 for x in eps[:32000])
        assert all(x[1]>=y[1]for x,y in zip(eps,eps[1:]))
        assert math.isclose(eps[-1][1],.000003 if arm in ("joint","settle")else .0003)
    fake=dict(seed=1,arm="joint",trainer=p.sf.digest(p.HERE/"breakwater_fit.py"),whole="a"*64,
              files={q:[p.COUNT*4 if q.endswith(".f32")else 1,"a"*64] for q in p.NAMES})
    assert p.header(json.dumps(fake).encode(),1,"joint")==fake
    for v in (dict(fake,seed=2),dict(fake,arm="even"),dict(fake,trainer="f"*64),
              dict(fake,whole="b"*64),dict(fake,files=dict(fake["files"],more=[1,"c"*64]))):
        try:p.header(json.dumps(v).encode(),1,"joint")
        except ValueError:continue
        raise AssertionError("unexpected receipt")
    print("BREAKWATER 192000 schedule entries, prefix, paired AdamW, receipt refusal, worst clip error",clip())


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    main()
