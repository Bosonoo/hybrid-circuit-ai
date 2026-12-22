"""No fitting. Check split, matching, gates and the real parent on all earlier choices."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import draftroomr_run as run
from draftroomr_run import cases,signature,fit


def fixture():
    assert run.LOCK==cases.seal()
    for part in cases.PANELS:
        out=[]
        for j,block in cases.blocks(part):
            for y,t in block:
                l,q,w=[float(y==i) for i in range(3)]
                out.append(dict(j=j,pick=y,y=y,draft=l,chat=q,wait=w,bag=j,exact=1,
                                message=signature(t),outside=j,pieces=1))
        t=cases.summary(part,out)
        assert t["correct"]==len(out)
        if part in (*cases.EXPLICIT,"meaning"):
            assert t["safe"]
            out[2].update(wait=0.,chat=1.,pick=1)
            assert not cases.summary(part,out)["safe"]
    baseline=dict(placement=1,familiar=1,fresh=1,total=92,implicit=6,aside=45,prior_wrong=1,prior_unsafe=0)
    arms={k:dict(baseline) for k in cases.LEVELS}
    arms["varied"]["implicit"]=8
    assert cases.decision(arms)[2]["advantage"]==1
    arms["varied"]["prior_wrong"]=2
    assert not cases.decision(arms)[2]["passed"]


def test(h,i):
    fit.init(i)
    port=fit.keys(h)
    x,y,plan=run.deck(port,i)
    world=run.material(h,i,port)
    print("matched",plan["shared"],plan["refresh"]["pieces"],plan["varied"]["pieces"],flush=True)
    z=run.read(run.before.folder(h,i)/"result.json")
    for k in cases.PRIORS:
        cfg=run.config(h,i,k,plan)
        net=fit.load(h,i,k,run.COU)
        assert fit.fingerprint(net.state_dict())==cfg["parent"]["origin"]
        got=run.exam(world,net,k)
        assert all(got["items"][panel]==z["tables"]["crossed_"+k][panel] for panel in cases.base.PANELS)
        hist=run.read(fit.folder(h,i,k,run.COU)/"result.json")["panels"]["aside"]["rendered"]["items"]
        assert got["aside"]==hist
        print(i,k,"repeated choices and levels",len(hist),flush=True)


if __name__=="__main__":
    fixture()
    if len(sys.argv)==3:
        test(Path(sys.argv[1]),int(sys.argv[2]))
    print("DRAFTROOMR fixtures passed")
